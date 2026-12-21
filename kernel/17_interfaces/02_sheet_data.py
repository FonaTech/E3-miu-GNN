

class Mixed2DArchive:
    """Validate and index a released corpus without materializing atomic graphs."""

    def __init__(self, root, mode="joint", *, include_unsafe_train=False,
                 baseline=False, prototype_holdout=False, seed=0, joint_mass_rows=None, companion=None):
        self.root = Path(root).expanduser().resolve()
        self.mode = mode
        self.seed = seed
        self.pes = mode in {"pretrain", "ground", "joint"}
        self.optical = mode in {"response", "joint"}
        if not (self.pes or self.optical):
            raise ValueError(f"Unknown mixed-2D mode {mode!r}")
        if prototype_holdout and mode != "response":
            raise ValueError("Prototype holdout is an independent response-only experiment")
        self.prototype_holdout = prototype_holdout
        self.baseline = baseline
        if not HAS_H5PY:
            raise RuntimeError("Mixed-2D data requires h5py")
        self.source = _m2d_source(self.root, companion)
        if self.source is None:
            raise ValueError(f"Unrecognized mixed-2D dataset: {self.root}")
        self.integrated = self.source.integrated
        self.sheet_only = self.source.ground is not None and self.source.mass is None
        source = self.source.mass if mode == "pretrain" else self.source.ground
        if source is None:
            raise ValueError("Mass pretraining requires a detected mass partition. Use ground, response or joint for the sheet archive."
                             if mode == "pretrain" else "This mode requires 2D structures.")
        if self.optical and self.source.response is None:
            raise ValueError("This mode requires the matching 2D response labels.")
        if self.prototype_holdout and self.source.protocol is None:
            raise ValueError("The independent prototype assignments are missing.")
        if joint_mass_rows is None:
            joint_mass_rows = _M2D_DEFAULT_MASS_ROWS if self.integrated and self.source.mass and mode == "joint" else 0
        if joint_mass_rows < -1 or (joint_mass_rows and (not self.integrated or self.source.mass is None or mode not in {"ground", "joint"})):
            raise ValueError("Foundation rows require an integrated mass partition in ground or joint mode.")
        self.joint_mass_rows = joint_mass_rows
        expected = (_M2D_JOINT_COLLECTION if self.integrated else
                    ("mass-l1-v1" if mode == "pretrain" else "mixed-2d-l1-v1"))
        self.plan = prepare_hdf5_stream_plan(str(source), val_fraction=.1, seed=seed)
        self.is_sheet = mode != "pretrain"
        self.responses = self.source.response
        self.tables = {}
        self.grids = {}
        self.response_support = {}
        self.coverage = {}
        self.electronic_priors = {}
        self.zs = set(self.plan.elements)
        # Stable species indexing permits a pretrain -> ground/response checkpoint transfer.
        peer = self.source.ground if mode == "pretrain" else self.source.mass
        if not self.integrated and peer is not None:
            with h5py.File(peer, "r") as h:
                numbers = h["structures/atomic_numbers"]
                for start in range(0, len(numbers), 1_000_000):
                    self.zs.update(map(int, np.unique(numbers[start:start + 1_000_000])))
        self.zs = tuple(sorted(self.zs))
        self.split = np.asarray(self.plan.split_values)
        n = len(self.split)
        empty = np.zeros(n, dtype=bool)
        masks = self.plan.label_masks
        self.energy_mask = masks.get("energy", empty)
        with h5py.File(source, "r") as h:
            if h.attrs.get("collection") != expected:
                raise ValueError(f"Unexpected collection in {source}")
            for key, unit in (("energy", "eV"), ("forces", "eV/angstrom")):
                if masks.get(key, empty).any() or f"labels/{key}" in h:
                    _m2d_require_units(h, "labels/" + key, unit)
            safe_key = "train_2d_strict" if self.is_sheet else "train_2d_transfer"
            self.train_mask = np.ones(n, dtype=bool) if include_unsafe_train else h["metadata/" + safe_key][:]
            self.valid = ~h["metadata/duplicate_cross_split"][:] if self.is_sheet else ~empty
            self.reference_labels = h["metadata/energy_reference"].asstr()[:]
            self.ids = h["metadata/sample_id"].asstr()[:] if self.optical else None
            self.is_2d_source = (h["metadata/is_2d_source"][:] if self.integrated else
                                 np.full(n, self.is_sheet, dtype=bool))
            self.mass_joint = h["metadata/train_mass_joint"][:] if self.joint_mass_rows else empty
            if self.integrated and bool(h.attrs.get("sheet_only", False)) and (not self.is_2d_source.all() or h["metadata/train_mass_joint"][:].any()):
                raise ValueError("A sheet-only bundle contains mass rows")
            if np.any(self.mass_joint & (self.is_2d_source | (self.split != "train"))):
                raise ValueError("Joint mass training mask includes an invalid partition or split")
            self.auxiliary = {}
            if self.optical:
                self.electronic_priors.update(_m2d_electronic_axes(h,n))
            if self.is_sheet:
                for name, spec in _M2D_L1_TARGETS.items():
                    if not spec.mask.startswith("ground_aux/") or spec.mask not in h:
                        continue
                    bits = h[spec.mask][:].astype(bool, copy=False)
                    if not bits.any():
                        continue
                    label = spec.mask.replace("/masks/", "/labels/", 1)
                    _m2d_require_units(h, label, spec.unit)
                    self.auxiliary[name] = label
                    self.coverage[name] = bits
            if not self.is_sheet or self.joint_mass_rows:
                if masks.get("stress", empty).any() or "labels/stress" in h:
                    _m2d_require_units(h, "labels/stress", "eV/angstrom^3")
                self.coverage["stress_3d"] = masks.get("stress", empty)
        gap = self.electronic_priors.get("fundamental_gap")
        if self.electronic_priors or "stress_sheet" in self.coverage:
            label_masks = dict(self.plan.label_masks)
            for name in _TRANSITION_LABELS.keys() & self.electronic_priors.keys():
                label_masks[name] = label_masks.get(name, empty) | np.isfinite(self.electronic_priors[name])
            for label in ("stress_sheet", "stress_wire"):
                if label in self.coverage:
                    label_masks[label] = self.coverage[label]
            classes = self.plan.gap_classes
            if gap is not None:
                legacy = _gap_classes_numpy(gap, np.isfinite(gap))
                classes = legacy if classes is None else np.where(classes > 0, classes, legacy)
                label_masks["band_gap"] = classes > 0
            self.plan = replace(self.plan, label_masks=label_masks, gap_classes=classes)
        self.coverage.update(energy=self.energy_mask, forces=masks.get("forces", empty))
        # Some DFPT rows carry stress only. Keep those in a derivative-only reference.
        self.reference_labels[self.reference_labels == ""] = "geometry-only"
        if np.any(self.energy_mask & (self.reference_labels == "geometry-only")):
            raise ValueError("Observed energy without a reference ID")
        reference_rows = self.is_2d_source == self.is_sheet
        if self.joint_mass_rows:
            reference_rows = reference_rows | self.mass_joint
        self.references = tuple(sorted(set(self.reference_labels[reference_rows]))) if self.pes else ()
        self.reference_index = {name: i for i, name in enumerate(self.references)}
        self.response_mask = empty.copy()
        if self.optical:
            self._index_responses()

    def _index_responses(self):
        n = len(self.split)
        expected_units = {
            "electronic_linear_optical": ("response/labels/electronic", "angstrom"),
            "ionic_relaxed_static": ("response/labels/ionic", "angstrom"),
            "bse": ("labels/polarizability_diag", "angstrom"),
            "shg": ("labels/chi2_sheet", "nm^2/V"),
        }
        with h5py.File(self.responses, "r") as handle:
            h = handle["responses"] if self.integrated else handle
            if h.attrs.get("schema_version") != "mixed-2d-response-v1":
                raise ValueError("Unsupported mixed-2D response file")
            for task in _M2D_RESPONSE_TASKS:
                if self.prototype_holdout and task in {"bse", "shg"}:
                    continue
                g = h[task]
                _m2d_require_units(g, *expected_units[task])
                rows = g["ground_row"][:]
                ids = g["metadata/sample_id" if "metadata" in g else "uid"].asstr()[:]
                if (rows.ndim != 1 or len(rows) != len(ids) or len(np.unique(rows)) != len(rows)
                        or np.any(rows < 0) or np.any(rows >= n)
                        or not self.is_2d_source[rows].all()
                        or any(self.ids[row] != "c2db:" + uid for row, uid in zip(rows, ids))):
                    raise ValueError(f"Response-to-structure join mismatch for {task}")
                if "metadata" in g and np.any(g["metadata/split"].asstr()[:] != self.split[rows]):
                    raise ValueError(f"Mixed-2D split mismatch for {task}")
                keep = np.ones(len(rows), dtype=bool)
                if self.baseline:
                    key = "metadata/baseline_subset" if "metadata" in g else "baseline_stable"
                    keep &= g[key][:]
                table = np.full(n, -1, dtype=np.int64)
                table[rows[keep]] = np.flatnonzero(keep)
                self.tables[task] = table
            self.response_support = _m2d_support(h, n, self.tables)
            self.response_mask = np.logical_or.reduce(list(self.response_support.values()))
            self.grids["rpa"] = h["electronic_linear_optical/response/energy_grid"][:]
            bse_upper = 5.0
            if "bse" in self.tables and "bse/native_energy" in h:
                native_e = h["bse/native_energy"]
                if len(native_e):
                    obs_max = 0.0
                    for off in range(0, len(native_e), 1_000_000):
                        chunk = np.asarray(native_e[off:off + 1_000_000], dtype=np.float64)
                        finite = chunk[np.isfinite(chunk)]
                        if finite.size:
                            obs_max = max(obs_max, float(finite.max()))
                    if obs_max > bse_upper:
                        bse_upper = math.ceil(obs_max * 50.0) / 50.0
            self.grids["bse"] = np.linspace(0., bse_upper, int(round(bse_upper / 0.02)) + 1, dtype=np.float64)
            self.grids["shg"] = h["shg/photon_energy"][:]
            for label, grid in self.grids.items():
                if len(grid) < 2 or not np.isfinite(grid).all() or not np.all(np.diff(grid) > 0):
                    raise ValueError(f"Invalid frequency grid for {label}")
            if self.grids["rpa"][0] != 0.:
                raise ValueError("RPA archive must start at zero to tie its electronic response")
            if "bse" in self.tables:
                axis_path = "bse/masks/polarizability_diag_axis"
                axes = h[axis_path][:] if axis_path in h else np.diff(h["bse/channel_ptr"][:]).reshape(-1, 3) > 0
                self.bse_observed_axes = tuple(bool(v) for v in axes.any(axis=0))
            else:
                self.bse_observed_axes = (False, False, False)
        if self.prototype_holdout:
            if self.integrated:
                with h5py.File(self.root, "r") as handle:
                    assignments = bytes(handle["protocol/prototype_holdout_jsonl"][:]).splitlines()
            else:
                assignments = self.source.protocol.read_bytes().splitlines()
            if not assignments:
                raise ValueError("Prototype holdout has no assignment records")
            if assignments:
                owners = {}
                unique_prototypes = {}
                covered = {task: set() for task in self.tables}
                for line in assignments:
                    x = json.loads(line)
                    task = x["task"]
                    if task not in self.tables:
                        continue
                    row, split = int(x["ground_row"]), x["split"]
                    if self.tables[task][row] < 0 and self.baseline:
                        continue
                    if (self.ids[row] != "c2db:" + x["uid"]
                            or int(self.tables[task][row]) != int(x["response_row"])
                            or split not in {"train", "val", "test"}
                            or owners.setdefault(row, split) != split
                            or unique_prototypes.setdefault(x["prototype"], split) != split):
                        raise ValueError("Prototype holdout is inconsistent")
                    covered[task].add(row)
                for task, table in self.tables.items():
                    if covered[task] != set(np.flatnonzero(table >= 0)):
                        raise ValueError(f"Incomplete prototype holdout for {task}")
                self.alt_split = np.full(n, "", dtype="<U5")
                for row, value in owners.items():
                    self.alt_split[row] = value

    def indices_for(self, task, split, *, limit=0, epoch=0, weights=None, fraction=1.):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {split!r}")
        if task == "mass" and not self.joint_mass_rows:
            return np.array([], dtype=np.int64)
        support = self.response_support if task == "response" else self.coverage
        if weights is not None:
            support = {name: bits for name, bits in support.items() if weights.get(name, 0.) > 0.}
        if not support:
            return np.array([], dtype=np.int64)
        available = np.logical_or.reduce([
            bits.reshape(len(self.split), -1).any(axis=1) if bits.ndim > 1 else bits
            for bits in support.values()
        ])
        assignment = self.alt_split if self.prototype_holdout else self.split
        if task == "mass":
            eligible = self.mass_joint if split == "train" else (
                ~self.is_2d_source & (assignment == split)
            )
            mask = self.valid & eligible & available
        else:
            mask = self.valid & available & (assignment == split)
            if task == "pes":
                mask &= self.is_2d_source == self.is_sheet
            if split == "train" and not self.prototype_holdout:
                mask &= self.train_mask
        rows = np.flatnonzero(mask)
        caps = [value for value in (limit, self.joint_mass_rows if task == "mass" else 0) if value > 0]
        if fraction < 1.:
            caps.append(max(len(support), int(math.ceil(len(rows) * fraction))))
        limit = min(caps, default=len(rows))
        if len(rows) <= limit:
            return rows
        # Sample fixed split membership. Preserve rare observed targets when possible.
        split_seed = {"train": 0, "val": 1, "test": 2}[split]
        rng = np.random.default_rng(self.seed + split_seed + (786433 + epoch if task == "mass" else 0))
        pending = [bits[rows].reshape(len(rows), -1).any(axis=1)
                   for bits in support.values() if bits[rows].any()]
        ordered = rng.permutation(len(rows))
        chosen = []
        if task == "response" and "rpa" in support and "fundamental_gap" in self.electronic_priors and limit >= 2:
            gap = self.electronic_priors["fundamental_gap"][rows]
            observed = support["rpa"][rows].reshape(len(rows), -1).any(axis=1)
            low = observed & (gap <= _M2D_LOW_GAP_EV)
            regular = observed & (gap > _M2D_LOW_GAP_EV)
            if low.any() and regular.any():
                chosen = [int(ordered[stratum[ordered]][0]) for stratum in (low, regular)]
                pending = [bits for bits in pending if not bits[chosen].any()]
        while pending and len(chosen) < limit:
            scores = np.sum(pending, axis=0)
            i = int(ordered[np.argmax(scores[ordered])])
            if scores[i] == 0:
                break
            chosen.append(i)
            pending = [bits for bits in pending if not bits[i]]
        remaining = ordered[~np.isin(ordered, chosen)]
        return np.sort(rows[np.r_[np.asarray(chosen, dtype=int), remaining[:limit-len(chosen)]]])


class Mixed2DGraphDataset(HDF5AtomicDataDataset):
    """Align observations by structure and attach native masks to PyG graphs."""

    def __init__(self, archive, stream, indices, *, cutoff, z_table, topology_cache=None):
        self.archive = archive
        self.stream = stream
        self._response_handle = None
        self._response_pid = None
        self.native_dtype = torch.get_default_dtype()
        super().__init__(archive.plan, indices, cutoff=cutoff, z_table=z_table, topology_cache=topology_cache)

    def close(self):
        if self._response_handle is not None:
            try:
                self._response_handle.close()
            except Exception:
                pass
            self._response_handle = None
        super().close()

    def __getstate__(self):
        values = super().__getstate__()
        values["_response_handle"] = None
        values["_response_pid"] = None
        return values

    @staticmethod
    def _attach(graph, key, value, mask):
        value, mask = _clean_masked_label(value, mask)
        graph["m2d_" + key] = torch.as_tensor(value, dtype=torch.get_default_dtype()).unsqueeze(0)
        graph["m2d_mask_" + key] = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)

    @staticmethod
    def _attach_unified(graph, key, value, mask=None):
        """Attach an optical field with the PyG graph-level leading axis."""
        if mask is not None:
            value, mask = _clean_masked_label(value, mask)
        tensor = torch.as_tensor(np.asarray(value), dtype=torch.get_default_dtype())
        graph[key] = tensor.unsqueeze(0)
        if mask is not None:
            graph[key + "_mask"] = torch.as_tensor(
                np.asarray(mask), dtype=torch.bool
            ).unsqueeze(0)

    @staticmethod
    def _diagonal_full(values, mask):
        """Expand a measured diagonal ``(F, 3, 2)`` into a full Cartesian tensor."""
        values, mask = _clean_masked_label(values, mask)
        result = np.zeros(values.shape[:1] + (3, 3, 2), dtype=values.dtype)
        full_mask = np.zeros(result.shape, dtype=bool)
        for axis in range(3):
            result[:, axis, axis, :] = values[:, axis, :]
            full_mask[:, axis, axis, :] = mask[:, axis, :]
        return result, full_mask

    def __getitems__(self, items):
        graphs = super().__getitems__(items)
        if self.stream in {"response", "joint"}:
            if self._response_handle is None or self._response_pid != os.getpid():
                if self._response_handle is not None:
                    self._response_handle.close()
                self._response_handle = h5py.File(self.archive.responses, "r")
                self._response_pid = os.getpid()
        for item, graph in zip(items, graphs):
            row = int(self.indices[item])
            ref = self.archive.reference_index.get(self.archive.reference_labels[row], 0)
            graph.energy_reference_slot = torch.tensor([ref], dtype=torch.long)
            graph.mixed2d_foundation = torch.tensor([not self.archive.is_2d_source[row]])
            if self.stream in {"pes", "joint"}:
                if "stress_sheet" in self.archive.auxiliary or "stiffness_sheet" in self.archive.auxiliary:
                    graph.m2d_sheet_frame = _l1_sheet_frame(graph.cell, graph.pbc)
                for name, label in self.archive.auxiliary.items():
                    value = self._source_handle[label][row]
                    mask = self.archive.coverage[name][row]
                    if name == "stiffness_sheet":
                        value, mask = _clean_masked_label(value, mask)
                        value, mask = _stiffness_sheet_to_model_frame(
                            value, graph.cell, graph.pbc, mask,
                            frame=_sheet_label_frame(self._source_handle, self._source_handle[label], row))
                    value, mask = _clean_masked_label(value, mask)
                    self._attach(graph, _M2D_L1_TARGETS[name].l1_batch[4:], value, mask)
                    # The unified training and evaluation contract reads the
                    # bare label names as (1, ...) tensors with an element mask.
                    if name == "stress_sheet":
                        self._attach_sheet_stress(graph, value, mask)
                    elif name == "stiffness_sheet":
                        self._attach_unified(graph, "stiffness_sheet", value, mask)
                    elif name == "binding_energy_areal":
                        self._attach_unified(graph, name, value, mask)
            if self.stream in {"response", "joint"}:
                self._attach_responses(graph, row)
        return graphs

    @staticmethod
    def _attach_sheet_stress(graph, value, mask):
        """Emit the archive's in-plane sheet stress as the unified 3x3 label.

        The archive stores the 2x2 block in the source Cartesian xy axes (the
        retired loop projected the prediction onto those axes). The block is
        embedded only when the sheet normal is the z axis, which is the case
        for every C2DB-style row; any other orientation stays unlabeled
        rather than being supervised against a wrongly placed tensor.
        """
        block = np.asarray(value, dtype=float).reshape(2, 2)
        observed = bool(np.asarray(mask, dtype=bool).all()) and bool(np.isfinite(block).all())
        _, normal, eligible = _l1_sheet_geometry(graph.cell, graph.pbc)
        observed = observed and bool(eligible.all()) and abs(float(normal.reshape(-1)[2])) > 1.0 - 1e-8
        # A half-measured 2x2 block would place an unobserved zero next to an
        # observed entry after the major-symmetry average; require a full mask.
        tensor = np.zeros((3, 3), dtype=float)
        if observed:
            tensor[:2, :2] = 0.5 * (block + block.T)
        graph.stress_sheet = torch.as_tensor(
            tensor, dtype=torch.get_default_dtype()).view(1, 3, 3)
        graph.stress_sheet_weight = torch.tensor(
            float(observed), dtype=torch.get_default_dtype())

    def _attach_responses(self, graph, row):
        archive = self.archive
        h = self._response_handle["responses"] if archive.integrated else self._response_handle
        electronic, optical, ionic, static = self._dielectric_targets(h, row)
        for name, values in archive.electronic_priors.items():
            value = values[row]
            known = bool(np.isfinite(value))
            self._attach(graph, name, value if known else 0., known)
            if name in _TRANSITION_LABELS and not bool(graph[name + "_mask"]):
                self._attach_unified(graph, name, float(value) if known else 0., np.asarray(known))
        for key, target in zip(("electronic", "rpa", "ionic", "relaxed"), (electronic, optical, ionic, static)):
            self._attach(graph, key, *target)
        bse_target = shg_target = None
        exciton = None
        if "bse" in archive.tables:
            bse_row = archive.tables["bse"][row]
            # This archive stores native photon energies before the panel scissor correction.
            graph.bse_native_axis.fill_(True)
            if "bse_resonant_eta_ev" in h["bse"].attrs:
                graph.bse_resonant_eta_ev.fill_(_bse_eta(h["bse"].attrs["bse_resonant_eta_ev"]))
            target, mask = self._bse_spectrum(h["bse"], bse_row, archive.grids["bse"])
            self._attach(graph, "bse", target, mask)
            bse_target = (target, mask)
            binding = float(h["bse/labels/binding_energy"][bse_row]) if bse_row >= 0 else 0.
            known = h["bse/masks/binding_energy"][bse_row] if bse_row >= 0 else False
            binding, known = _clean_masked_label(binding, known)
            self._attach(graph, "exciton_binding", binding, known)
            exciton = (binding, known)
        if "shg" in archive.tables:
            srow = archive.tables["shg"][row]
            shg = np.zeros((len(archive.grids["shg"]), 3, 3, 3, 2))
            if srow >= 0:
                raw = h["shg/labels/chi2_sheet"][srow]
                shg = np.stack((raw.real, raw.imag), axis=-1)
            known = h["shg/masks/chi2_sheet"][srow] if srow >= 0 else False
            shg, known = _clean_masked_label(shg, known)
            self._attach(graph, "shg", shg, known)
            shg_target = (shg, known)
        self._attach_stage_b(graph, row, electronic, optical, bse_target, shg_target,
                             (ionic, static), exciton)

    def _attach_stage_b(self, graph, row, electronic, optical, bse_target, shg_target,
                        dielectric=None, exciton=None):
        """Emit the shared optical fields in addition to legacy names."""
        archive = self.archive
        rpa_values, rpa_mask = self._diagonal_full(optical[0], optical[1])
        # This archive labels the interband response; the convention is independent of periodic rank.
        graph.rpa_interband_only = torch.tensor([True])
        self._attach_unified(graph, "rpa_spectrum", rpa_values, rpa_mask)
        self._attach_unified(graph, "rpa_energy", np.asarray(archive.grids["rpa"]))
        if bse_target is not None:
            bse_values, bse_mask = self._diagonal_full(*bse_target)
            self._attach_unified(graph, "bse_spectrum", bse_values, bse_mask)
            self._attach_unified(graph, "bse_energy", np.asarray(archive.grids["bse"]))
        if shg_target is not None:
            values, known = shg_target
            mask = np.broadcast_to(np.asarray(known, dtype=bool), values.shape).copy()
            self._attach_unified(graph, "shg_spectrum", values, mask)
            self._attach_unified(graph, "shg_energy", np.asarray(archive.grids["shg"]))
        # The archive's electronic tensor is the C2DB sheet polarizability
        # alpha_2D = alpha/A (Angstrom), an intensive quantity. It is the label
        # of the reduced head, not of the extensive full-cell alpha_static.
        tensor, tensor_mask = electronic
        self._attach_unified(graph, "static_polarizability_reduced", tensor, tensor_mask)
        # The archive stores C2DB sheet alpha in Angstrom (alpha_2D = alpha/A),
        # the reduced measure of the ionic and relaxed tensors as well. Each
        # keeps its own mask: samples may carry only one of the three.
        if dielectric is not None:
            for key, (value, observed) in zip(
                    ("ionic_polarizability_reduced", "relaxed_polarizability_reduced"),
                    dielectric):
                self._attach_unified(graph, key, value, observed)
        if exciton is not None:
            value, known = exciton
            self._attach_unified(graph, "exciton_binding", float(value),
                                 np.asarray(known, dtype=bool))
        gap = archive.electronic_priors.get("fundamental_gap")
        known = gap is not None and bool(np.isfinite(gap[row]))
        if not bool(graph.band_gap_mask):
            if known:
                graph.gap_method = "PBE"  # This fallback is the archive’s explicitly labeled gap_pbe.
            self._attach_unified(
                graph, "band_gap", float(gap[row]) if known else 0.0,
                np.asarray(known, dtype=bool),
            )
        graph.optical_gap = graph.band_gap
        graph.optical_gap_mask = graph.band_gap_mask

    def _dielectric_targets(self, h, row):
        archive = self.archive
        erow = archive.tables["electronic_linear_optical"][row]
        irow = archive.tables["ionic_relaxed_static"][row]
        rpa_shape = (len(archive.grids["rpa"]), 3, 2)
        def read(group, index, key, shape):
            if index < 0:
                return np.zeros(shape), np.zeros(shape, dtype=bool)
            return _clean_masked_label(group["labels/" + key][index], group["masks/" + key][index])
        e = h["electronic_linear_optical/response"]
        i = h["ionic_relaxed_static/response"]
        electronic = read(e, erow, "electronic", (3, 3))
        if irow >= 0 and not electronic[1].all():
            fallback, known = read(i, irow, "electronic", (3, 3))
            primary, observed = electronic
            electronic = np.where(observed, primary, fallback), observed | known
        optical, mask = read(e, erow, "optical_diag", rpa_shape)
        # Zero frequency is already supervised by the shared static electronic target.
        mask[0] = False
        optical[0] = 0.
        return electronic, (optical, mask), read(i, irow, "ionic", (3, 3)), read(i, irow, "relaxed", (3, 3))

    @staticmethod
    def _bse_spectrum(h, row, grid):
        result = np.zeros((len(grid), 3, 2))
        mask = np.zeros(result.shape, dtype=bool)
        if row < 0:
            return result, mask
        axes = (h["masks/polarizability_diag_axis"][row] if "masks/polarizability_diag_axis" in h
                else np.ones(3, dtype=bool))
        if not np.isfinite(axes).all():
            raise ValueError(f"Nonfinite BSE observation mask at row {row}")
        ptr = h["channel_ptr"][3*row:3*row+4]
        for axis, (start, stop) in enumerate(zip(ptr[:-1], ptr[1:])):
            if not axes[axis] or stop <= start:
                continue
            energy = h["native_energy"][start:stop]
            values = h["labels/polarizability_diag"][start:stop]
            if not np.isfinite(energy).all() or (np.diff(energy) < 0).any():
                raise ValueError(f"Invalid BSE photon energies at row {row}, axis {axis}")
            support = (grid >= energy[0]) & (grid <= energy[-1])
            for part in range(2):
                result[support, axis, part] = np.interp(grid[support], energy, values[:, part])
            mask[support, axis] = True
        return _clean_masked_label(result, mask)


def _mixed2d_archive_for_config(cfg) -> Optional[Mixed2DArchive]:
    """Return the archive adapter when ``cfg.dataset`` is a mixed L1/L2 bundle."""
    if not (HAS_H5PY and getattr(cfg, "dataset", "")):
        return None
    kind = _m2d_file_kind(cfg.dataset) if _is_hdf5_path(cfg.dataset) else None
    if kind is None:
        return None
    mode = {"base": "ground", "pretrain": "ground", "ground": "ground",
            "response": "response", "joint": "joint"}.get(
                str(getattr(cfg, "mode", "joint")).strip().lower())
    if mode is None:
        raise ValueError(
            f"Mixed L1/L2 archives require mode base/response/joint, got {cfg.mode!r}"
        )
    if kind == "mass" and mode == "ground":
        mode = "pretrain"
    companion = (getattr(cfg, "companion", None) or getattr(cfg, "response_data", "")
                 or getattr(cfg, "static_data", "") or None)
    return Mixed2DArchive(
        cfg.dataset, mode, seed=int(getattr(cfg, "seed", 0)),
        include_unsafe_train=bool(getattr(cfg, "mixed2d_include_unsafe_train", False)),
        baseline=bool(getattr(cfg, "mixed2d_baseline", False)),
        prototype_holdout=bool(getattr(cfg, "mixed2d_prototype_holdout", False)),
        joint_mass_rows=getattr(cfg, "mixed2d_joint_mass_rows", None),
        companion=companion or None,
    )


def _mixed2d_dataset_indices(archive: Mixed2DArchive, split: str, *,
                             fraction: float = 1.0, seed: int = 0,
                             include_foundation: bool = False) -> np.ndarray:
    """Select PES, response, and gap-supervised rows from one split.

    The gap-only rows let Joint mode train on 2D structures that carry a
    PBE band-gap label but lack PES or optical-response labels, feeding the
    ``optical_prior`` anchor loss without requiring a spectrum target.
    Joint training and its validation add independently capped foundation
    rows after subsampling the 2D partition.
    """
    parts = []
    if archive.pes:
        parts.append(archive.indices_for("pes", split))
    if archive.optical:
        parts.append(archive.indices_for("response", split))
    # Include 2D rows that have a finite fundamental_gap but may lack
    # PES / optical labels, so Joint mode can supervise the gap prior.
    # In Response-only mode, if the optical rows contain only one gap class
    # (e.g., all insulators because BSE/SHG are gapped), deterministically add a
    # balanced slice of gap-labeled rows from the missing class so the metal/
    # insulator classifier receives both classes in train and validation.
    gap = archive.electronic_priors.get("fundamental_gap")
    if gap is not None:
        assignment = archive.alt_split if archive.prototype_holdout else archive.split
        gap_mask = (
            archive.valid
            & (assignment == split)
            & (archive.is_2d_source == archive.is_sheet)
            & np.isfinite(gap)
        )
        if split == "train" and not archive.prototype_holdout:
            gap_mask &= archive.train_mask
        if archive.pes:
            parts.append(np.flatnonzero(gap_mask))
        elif archive.optical and parts:
            current = np.unique(np.concatenate(parts)).astype(np.int64, copy=False)
            cur_cls = _gap_classes_numpy(gap[current], np.isfinite(gap[current]))
            n_zero = int((cur_cls == 1).sum())
            n_pos = int((cur_cls == 2).sum())
            if (n_zero > 0) != (n_pos > 0):
                missing_class = 1 if n_zero == 0 else 2
                present_count = n_pos if missing_class == 1 else n_zero
                all_gap_cls = _gap_classes_numpy(gap, gap_mask)
                candidates = np.flatnonzero(all_gap_cls == missing_class)
                candidates = candidates[~np.isin(candidates, current)]
                if candidates.size > 0:
                    take = min(int(candidates.size), max(64, int(present_count)))
                    rng_bal = np.random.default_rng(
                        int(seed) + 104729 + {"train": 0, "val": 1, "test": 2}.get(split, 3)
                    )
                    added = np.sort(rng_bal.choice(candidates, size=take, replace=False)).astype(np.int64)
                    parts.append(added)
    if not parts:
        return np.empty((0,), dtype=np.int64)
    rows = np.unique(np.concatenate(parts)).astype(np.int64, copy=False)
    if float(fraction) < 1.0 and rows.size > 1:
        rng = np.random.default_rng(int(seed) + {"train": 0, "val": 1, "test": 2}.get(split, 3))
        keep = max(1, int(math.ceil(rows.size * float(fraction))))
        # Stratified rare-target + dual-gap-class coverage before uniform fill so
        # subsampling preserves rare optical/mechanical labels and both gap classes.
        strata = []
        for bits in archive.response_support.values():
            sub = np.asarray(bits[rows], dtype=bool)
            if sub.any() and not sub.all():
                strata.append(sub)
        for bits in archive.coverage.values():
            sub = np.asarray(bits[rows], dtype=bool)
            if sub.ndim > 1:
                sub = sub.reshape(len(rows), -1).any(axis=1)
            if sub.any() and not sub.all():
                strata.append(sub)
        if gap is not None:
            row_cls = _gap_classes_numpy(gap[rows], np.isfinite(gap[rows]))
            for cls_id in (1, 2):
                sub = row_cls == cls_id
                if sub.any() and not sub.all():
                    strata.append(sub)
        if strata:
            # Sort rarest strata first; give each rare stratum proportional budget (at least 1).
            ordered = rng.permutation(rows.size)
            pos_rank = np.empty(rows.size, dtype=np.int64)
            pos_rank[ordered] = np.arange(rows.size, dtype=np.int64)
            chosen_mask = np.zeros(rows.size, dtype=bool)
            chosen_count = 0
            for sub in sorted(strata, key=lambda m: int(m.sum())):
                if chosen_count >= keep:
                    break
                want = max(1, int(math.ceil(int(sub.sum()) * float(fraction))))
                have = int((chosen_mask & sub).sum())
                need = min(want - have, keep - chosen_count)
                if need <= 0:
                    continue
                avail = np.flatnonzero(sub & ~chosen_mask)
                if avail.size == 0:
                    continue
                avail = avail[np.argsort(pos_rank[avail])]
                pick = avail[:need]
                chosen_mask[pick] = True
                chosen_count += int(pick.size)
            if chosen_count < keep:
                rest = ordered[~chosen_mask[ordered]][:keep - chosen_count]
                chosen_mask[rest] = True
            rows = np.sort(rows[chosen_mask]).astype(np.int64, copy=False)
        else:
            rows = np.sort(rng.choice(rows, size=keep, replace=False)).astype(np.int64, copy=False)
    if include_foundation and archive.joint_mass_rows:
        rows = np.union1d(rows, archive.indices_for("mass", split))
    return rows
