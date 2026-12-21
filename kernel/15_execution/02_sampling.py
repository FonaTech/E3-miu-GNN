

class _FixedGraphBatchSampler:
    """Plan exact MPS-safe batches in bounded windows on every dataset."""

    _PLAN_WINDOW = 8192
    _EDGE_SAMPLE_LIMIT = 8192

    def __init__(
        self,
        ds: Sequence[AtomicData],
        batch_size: int,
        seed: int,
        cfg: TrainConfig,
        max_edges: Optional[int] = None,
        shuffle: bool = True,
    ) -> None:
        self.ds = ds
        self.count = int(len(ds))
        self.edge_counts = getattr(ds, "edge_counts", None)
        self.structure_loads: List[int] = []
        self.edge_loads: List[int] = []
        self.requested_batch_size = int(batch_size)
        self.edge_budget = int(max_edges) if max_edges is not None else None
        self.oversized_structures = 0
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.gap_classes = None
        self.balance_codes = None
        self.force_strata = None
        if self.shuffle and cfg.balance_force_stress_batches:
            stratify = cfg.mode != "response" and cfg.w_forces > 0
            if isinstance(ds, HDF5AtomicDataDataset):
                rows = ds.indices
                masks = ds.plan.label_masks
                classes = ds.plan.gap_classes
                if isinstance(ds, Mixed2DGraphDataset):
                    m2d_gap = ds.archive.electronic_priors.get("fundamental_gap")
                    if m2d_gap is not None:
                        m2d_cls = _gap_classes_numpy(m2d_gap, np.isfinite(m2d_gap))
                        if classes is None:
                            classes = m2d_cls
                        else:
                            classes = np.where(np.asarray(classes, dtype=np.int32) > 0,
                                               np.asarray(classes, dtype=np.int32), m2d_cls)
                if stratify:
                    self.force_strata = _stream_force_strata(ds.plan, rows)
            else:
                rows = np.arange(self.count)
                masks = {name: np.asarray([bool((torch.as_tensor(getattr(graph, name + "_weight", 0.)) > 0).any())
                                           for graph in ds])
                         for name in _STRESS_BALANCE_LABELS}
                classes = _gap_classes_numpy(
                    [float(getattr(graph, "band_gap", 0.)) for graph in ds],
                    [bool(getattr(graph, "band_gap_mask", False)) for graph in ds])
                if stratify:
                    self.force_strata = np.asarray([
                        _force_stratum(getattr(g, "configuration_type", None),
                                       float(g.forces.norm(dim=-1).max()), int(g.pbc.sum()))
                        if masks["forces"][i] else 0 for i, g in enumerate(ds)], dtype=np.uint8)
            response_codes = None
            if cfg.mode in ("joint", "response"):
                tier_specs = (
                    (("shg_spectrum", "shg", "w_shg"), ("bse_spectrum", "bse", "w_bse")),
                    (("rpa_spectrum", "rpa", "w_rpa"),
                     ("ipa_spectrum", "ipa", "w_ipa"),
                     ("ionic_polarizability_reduced", "ionic", "w_ionic_dielectric"),
                     ("relaxed_polarizability_reduced", "relaxed", "w_relaxed_dielectric"),
                     ("stiffness_sheet", "stiffness_sheet", "w_stiffness_sheet"),
                     ("binding_energy_areal", "binding_energy_areal", "w_binding_energy_areal")),
                )
                rc = np.zeros(len(rows), dtype=np.int32)
                for tier_bit, entries in enumerate(tier_specs):
                    tier_hit = np.zeros(len(rows), dtype=bool)
                    for h5_key, m2d_key, weight_attr in entries:
                        if float(getattr(cfg, weight_attr, 0.0) or 0.0) <= 0.0:
                            continue
                        obs = None
                        if isinstance(ds, Mixed2DGraphDataset):
                            src_bits = ds.archive.response_support.get(m2d_key)
                            if src_bits is None:
                                src_bits = ds.archive.coverage.get(m2d_key)
                            if src_bits is not None:
                                obs = np.asarray(src_bits[rows], dtype=bool)
                                if obs.ndim > 1:
                                    obs = obs.reshape(len(rows), -1).any(axis=1)
                        elif isinstance(ds, HDF5AtomicDataDataset):
                            if h5_key in masks:
                                obs = np.asarray(masks[h5_key][rows], dtype=bool)
                                if obs.ndim > 1:
                                    obs = obs.reshape(len(rows), -1).any(axis=1)
                        else:
                            obs = np.asarray([
                                bool(torch.as_tensor(getattr(graph, h5_key + "_mask", False)).any())
                                for graph in ds
                            ], dtype=bool)
                        if obs is not None and obs.any() and float(obs.mean()) < 0.5:
                            tier_hit |= obs
                    if tier_hit.any() and not tier_hit.all():
                        rc[tier_hit] |= 1 << tier_bit
                if np.any(rc != rc[0]):
                    response_codes = rc
            self.balance_codes = _mechanical_balance_codes(
                masks, rows, gap_classes=classes, force_strata=self.force_strata,
                response_codes=response_codes)
            if classes is not None:
                selected = classes[rows]
                if selected.size and np.any(selected != selected[0]):
                    self.gap_classes = selected
        self.drop_last = (
            self.balance_codes is None
            and _drop_training_remainder(self.count, self.requested_batch_size, self.shuffle)
        )
        self.epoch = 0
        self.lazy_plan = True
        self.edge_sample_size = 0
        self.sampled_mean_edges = float("nan")
        self.exact_steps = 0
        if (
            self.count
            and self.edge_counts is not None
            and self.edge_budget is not None
        ):
            sample_size = min(self.count, self._EDGE_SAMPLE_LIMIT)
            sample_indices = np.linspace(
                0, self.count - 1, num=sample_size, dtype=np.int64
            )
            sampled = np.asarray(
                self.edge_counts[sample_indices], dtype=np.int64
            )
            self.edge_sample_size = int(sampled.size)
            self.sampled_mean_edges = (
                float(np.mean(sampled)) if sampled.size else 0.0
            )
        self._prepared_batches = None
        self.exact_steps = self._count_epoch()
        self.estimated_steps = self.exact_steps

    def _epoch_batches(self) -> Iterable[List[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        indices = np.arange(self.count, dtype=np.int64)
        if self.shuffle:
            rng.shuffle(indices)
            if self.balance_codes is not None:
                if self.gap_classes is not None:
                    indices = _joint_label_balanced_epoch_order(
                        indices, self.balance_codes, self.requested_batch_size, rng)
                else:
                    indices = _label_balanced_epoch_order(
                        indices, self.balance_codes, self.requested_batch_size, rng)
        if self.edge_counts is None or self.edge_budget is None:
            if self.drop_last:
                indices = indices[:self.count - self.count % self.requested_batch_size]
            for start in range(0, len(indices), self.requested_batch_size):
                yield indices[start:start + self.requested_batch_size].tolist()
            return
        window_size = self.requested_batch_size if self.balance_codes is not None else self._PLAN_WINDOW
        for start in range(0, len(indices), window_size):
            window = indices[start:start + window_size]
            local, _ = _plan_structure_batches(
                self.edge_counts[window], self.requested_batch_size, max_load=self.edge_budget)
            for group in local:
                yield window[np.asarray(group, dtype=np.int64)].tolist()

    def _count_epoch(self) -> int:
        if self.edge_counts is not None and self.edge_budget is not None:
            self._prepared_batches = list(self._epoch_batches())
            return len(self._prepared_batches)
        if self.drop_last:
            return self.count // self.requested_batch_size
        return int(math.ceil(self.count / self.requested_batch_size))

    def __iter__(self) -> Iterable[List[int]]:
        # Materialize only the planned index lists for edge-limited MPS.
        # Other backends use DataLoader's global random sampler.
        if self._prepared_batches is None:
            epoch = list(self._epoch_batches())
        else:
            epoch = self._prepared_batches
        self._prepared_batches = None
        self.exact_steps = len(epoch)
        self.estimated_steps = self.exact_steps
        self.epoch += 1
        return iter(epoch)

    def __len__(self) -> int:
        if self._prepared_batches is None:
            self.exact_steps = self._count_epoch()
        return int(self.exact_steps)


class _CompositeCurriculumBatchSampler:
    """Shard-local OMat batches with rotating role-balanced Joint windows."""

    _EAGER_PLAN_LIMIT = 250_000
    _EDGE_SAMPLE_LIMIT = 8192
    _EDGE_READ_CHUNK = 8192

    def __init__(
        self,
        ds: CompositeAtomicDataDataset,
        batch_size: int,
        seed: int,
        cfg: TrainConfig,
        *,
        shuffle: bool,
        max_edges: Optional[int] = None,
    ) -> None:
        self.ds = ds
        self.balance_batches = bool(cfg.balance_force_stress_batches)
        self.foundation_ratio = float(getattr(cfg, "composite_joint_foundation_ratio", 4.0))
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.edge_budget = int(max_edges) if max_edges is not None else None
        self.edge_counts = getattr(ds, "edge_counts", None)
        self.requested_batch_size = int(self.batch_size)
        self.structure_loads: List[int] = []
        self.edge_loads: List[int] = []
        self.oversized_structures = 0
        self.epoch = 0
        self.omat_count = int(ds.omat_indices.size)
        self.large_count = int(ds.large_indices.size)
        self.stratify_forces = (shuffle and cfg.balance_force_stress_batches
                                and cfg.mode != "response" and cfg.w_forces > 0)
        self.force_strata = (_stream_force_strata(ds.plan.large_plan, ds.large_indices)
                             if self.stratify_forces else None)
        self.large_local = np.arange(
            self.omat_count, self.omat_count + self.large_count, dtype=np.int64
        )
        self.lazy_plan = True
        self.estimated_steps = 0
        self.exact_steps = 0
        self.edge_sample_size = 0
        self.sampled_mean_edges = float("nan")
        self._prepared_epoch = -1
        self._prepared_omat: Optional[Sequence[int]] = None
        self._prepared_large: Optional[np.ndarray] = None
        self._prepared_omat_step = 1
        self.omat_by_source: Dict[int, np.ndarray] = {}
        if self.omat_count and not ds.plan.omat_packed and not self.lazy_plan:
            orders = ds.plan.source_orders[ds.omat_indices]
            rows = ds.plan.row_indices[ds.omat_indices]
            for source_order in np.unique(orders):
                local = np.flatnonzero(orders == source_order).astype(np.uint32)
                self.omat_by_source[int(source_order)] = local[
                    np.argsort(rows[local], kind="stable")
                ]
        preview_count = self.omat_count
        if self.ds.plan.mode == "joint" and self.large_count:
            ratio = max(
                1e-12,
                self.foundation_ratio,
            )
            preview_count = min(
                self.omat_count,
                max(1, int(round(ratio * self.large_count))),
            )
        if not self.lazy_plan:
            preview = self._role_batches(
                np.arange(preview_count, dtype=np.int64)
            )
            preview.extend(self._role_batches(self.large_local))
            self._update_batch_stats(preview)

    def _omat_epoch_indices(self, rng: np.random.Generator) -> Sequence[int]:
        if self.omat_count == 0:
            return np.zeros((0,), dtype=np.int64)
        if self.ds.plan.mode != "joint" or self.large_count == 0:
            selected: Sequence[int] = (
                range(self.omat_count)
                if self.lazy_plan and not self.omat_by_source
                else np.arange(self.omat_count, dtype=np.uint32)
            )
        else:
            ratio = self.foundation_ratio
            if not math.isfinite(ratio) or ratio <= 0.0:
                raise ValueError(
                    "composite_joint_foundation_ratio must be finite and > 0"
                )
            target = min(self.omat_count, max(1, int(round(ratio * self.large_count))))
            if self.shuffle:
                return rng.choice(self.omat_count, target, replace=False).astype(np.uint32)
            selected = np.arange(target, dtype=np.uint32)
        if not self.omat_by_source:
            return selected
        selected_set = np.zeros((self.omat_count,), dtype=np.bool_)
        selected_set[selected] = True
        source_order = np.asarray(list(self.omat_by_source), dtype=np.int64)
        if self.shuffle:
            rng.shuffle(source_order)
        blocks: List[np.ndarray] = []
        for source in source_order:
            local = self.omat_by_source[int(source)]
            kept = local[selected_set[local]]
            if kept.size:
                blocks.append(kept)
        return np.concatenate(blocks) if blocks else np.zeros((0,), dtype=np.int64)

    def _role_batches(self, indices: Sequence[int]) -> List[List[int]]:
        values = np.asarray(indices, dtype=np.int64).reshape(-1)
        if values.size == 0:
            return []
        if self.edge_counts is None or self.edge_budget is None:
            return [
                values[start:start + self.batch_size].tolist()
                for start in range(0, int(values.size), self.batch_size)
            ]
        # Preserve source/selector order so packed HDF5 rows are read in
        # contiguous spans.  A sequential greedy split still enforces the
        # same edge budget; best-fit reordering would destroy read locality.
        loads = np.asarray(self.edge_counts[values], dtype=np.int64)
        batches: List[List[int]] = []
        current: List[int] = []
        current_load = 0
        for value, load in zip(values, loads):
            item = int(load)
            if current and (
                len(current) >= self.batch_size
                or current_load + item > self.edge_budget
            ):
                batches.append(current)
                current = []
                current_load = 0
            current.append(int(value))
            current_load += item
        if current:
            batches.append(current)
        return batches

    def _estimate_role_steps(self, count: int, *, local_offset: int) -> int:
        total = int(count)
        if total <= 0:
            return 0
        structure_steps = int(math.ceil(total / self.batch_size))
        if self.edge_counts is None or self.edge_budget is None:
            return structure_steps
        sample_size = min(self._EDGE_SAMPLE_LIMIT, total)
        sample_local = np.linspace(
            0, total - 1, num=sample_size, dtype=np.int64
        )
        sampled = np.asarray(
            self.edge_counts[sample_local + int(local_offset)], dtype=np.int64
        )
        self.edge_sample_size += int(sampled.size)
        mean_edges = float(np.mean(sampled)) if sampled.size else 0.0
        if math.isfinite(self.sampled_mean_edges):
            self.sampled_mean_edges = 0.5 * (
                self.sampled_mean_edges + mean_edges
            )
        else:
            self.sampled_mean_edges = mean_edges
        edge_steps = int(math.ceil(
            mean_edges * total / max(1, int(self.edge_budget))
        ))
        return max(structure_steps, edge_steps, 1)

    def _count_role_indices(self, indices: Sequence[int]) -> int:
        total = int(len(indices))
        if total <= 0:
            return 0
        if self.edge_counts is None or self.edge_budget is None:
            return int(math.ceil(total / self.batch_size))
        return _count_ordered_structure_batch_chunks(
            (
                self.edge_counts[np.asarray(
                    indices[start:min(total, start + self._EDGE_READ_CHUNK)],
                    dtype=np.int64,
                )]
                for start in range(0, total, self._EDGE_READ_CHUNK)
            ),
            self.batch_size,
            max_load=self.edge_budget,
        )

    def _prepare_epoch(self) -> None:
        if (
            self._prepared_epoch == self.epoch
            and self._prepared_omat is not None
            and self._prepared_large is not None
        ):
            return
        rng = np.random.default_rng(self.seed + self.epoch)
        omat = self._omat_epoch_indices(rng)
        large = self.large_local.copy()
        if self.shuffle:
            omat = (np.arange(len(omat), dtype=np.uint32) if isinstance(omat, range)
                    else np.asarray(omat, dtype=np.uint32))
            rng.shuffle(omat)
            if self.stratify_forces and len(omat):
                # OMat may be a compressed stream. Stratify its selected
                # sources here and balance actual forces after decoding.
                source = self.ds.plan.source_orders[self.ds.omat_indices[omat]]
                order = _label_balanced_epoch_order(np.arange(len(omat)), source, self.batch_size, rng)
                omat = omat[order]
            rng.shuffle(large)
            plan = self.ds.plan.large_plan
            balanced = None
            if self.balance_batches:
                balanced = _mechanical_balance_codes(
                    plan.label_masks, self.ds.large_indices, gap_classes=plan.gap_classes,
                    force_strata=self.force_strata)
            if balanced is not None:
                local = large - self.omat_count
                classes = plan.gap_classes
                selected = classes[self.ds.large_indices] if classes is not None else None
                sort = (_joint_label_balanced_epoch_order if selected is not None and selected.size
                        and np.any(selected != selected[0]) else _label_balanced_epoch_order)
                large = sort(local, balanced, self.batch_size, rng) + self.omat_count
            if self.edge_budget is None:
                if not self.stratify_forces and _drop_training_remainder(len(omat), self.batch_size, True):
                    omat = omat[:len(omat) - len(omat) % self.batch_size]
                if balanced is None and _drop_training_remainder(len(large), self.batch_size, True):
                    large = large[:len(large) - len(large) % self.batch_size]
        omat_steps = self._count_role_indices(omat)
        large_steps = self._count_role_indices(large)
        self.exact_steps = int(omat_steps + large_steps)
        self.estimated_steps = int(self.exact_steps)
        self._prepared_epoch = int(self.epoch)
        self._prepared_omat = omat
        self._prepared_large = large
        self._prepared_omat_step = max(
            1, int(math.ceil(omat_steps / max(1, large_steps)))
        )

    def _iter_role_batches(
        self, indices: Sequence[int]
    ) -> Iterable[List[int]]:
        total = int(len(indices))
        if total <= 0:
            return
        if self.edge_counts is None or self.edge_budget is None:
            for start in range(0, total, self.batch_size):
                values = indices[start:start + self.batch_size]
                if isinstance(values, np.ndarray):
                    yield values.astype(np.int64, copy=False).tolist()
                else:
                    yield [int(value) for value in values]
            return
        current: List[int] = []
        current_load = 0
        for start in range(0, total, self._EDGE_READ_CHUNK):
            end = min(total, start + self._EDGE_READ_CHUNK)
            values = np.asarray(indices[start:end], dtype=np.int64)
            loads = np.asarray(self.edge_counts[values], dtype=np.int64)
            for raw_value, raw_load in zip(values, loads):
                value = int(raw_value)
                load = int(raw_load)
                if current and (
                    len(current) >= self.batch_size
                    or current_load + load > int(self.edge_budget)
                ):
                    yield current
                    current = []
                    current_load = 0
                current.append(value)
                current_load += load
        if current:
            yield current

    @staticmethod
    def _interleave_batches(
        omat_batches: Iterable[List[int]],
        large_batches: Iterable[List[int]],
        omat_step: int,
    ) -> Iterable[List[int]]:
        omat_iterator = iter(omat_batches)
        large_iterator = iter(large_batches)
        omat_done = False
        for response_batch in large_iterator:
            if not omat_done:
                for _ in range(max(1, int(omat_step))):
                    try:
                        yield next(omat_iterator)
                    except StopIteration:
                        omat_done = True
                        break
            yield response_batch
        if not omat_done:
            yield from omat_iterator

    def _update_batch_stats(self, batches: Sequence[Sequence[int]]) -> None:
        self.structure_loads = [len(batch) for batch in batches]
        if self.edge_counts is not None:
            self.edge_loads = [
                int(np.sum(
                    self.edge_counts[np.asarray(batch, dtype=np.int64)],
                    dtype=np.int64,
                ))
                for batch in batches
            ]
            self.oversized_structures = int(sum(
                int(value > self.edge_budget)
                for value in self.edge_loads
            )) if self.edge_budget is not None else 0
        else:
            self.edge_loads = []
            self.oversized_structures = 0

    def __iter__(self) -> Iterable[List[int]]:
        self._prepare_epoch()
        omat = self._prepared_omat
        large = self._prepared_large
        omat_step = int(self._prepared_omat_step)
        if omat is None or large is None:
            raise RuntimeError("Composite batch epoch was not prepared")
        self._prepared_omat = None
        self._prepared_large = None
        self._prepared_epoch = -1
        if self.lazy_plan:
            omat_batches_iter = self._iter_role_batches(omat)
            large_batches_iter = self._iter_role_batches(large)
            self.epoch += 1
            return iter(self._interleave_batches(
                omat_batches_iter, large_batches_iter, omat_step
            ))
        omat_batches = self._role_batches(omat)
        large_batches = self._role_batches(large)
        if omat_batches and large_batches:
            merged: List[List[int]] = []
            omat_step = max(1, int(math.ceil(len(omat_batches) / len(large_batches))))
            cursor = 0
            for response_batch in large_batches:
                merged.extend(omat_batches[cursor:cursor + omat_step])
                cursor += omat_step
                merged.append(response_batch)
            merged.extend(omat_batches[cursor:])
        else:
            merged = omat_batches + large_batches
        self._update_batch_stats(merged)
        self.epoch += 1
        return iter(merged)

    def __len__(self) -> int:
        if self.lazy_plan:
            self._prepare_epoch()
            return max(1, int(self.exact_steps))
        if self.ds.plan.mode == "joint" and self.large_count:
            ratio = max(1e-12, self.foundation_ratio)
            omat_count = min(self.omat_count, max(1, int(round(ratio * self.large_count))))
        else:
            omat_count = self.omat_count
        if self.edge_counts is not None and self.edge_budget is not None:
            return len(self._role_batches(np.arange(omat_count, dtype=np.int64))) + len(
                self._role_batches(self.large_local)
            )
        return int(math.ceil(omat_count / self.batch_size)) + int(
            math.ceil(self.large_count / self.batch_size)
        )


def _loader_worker_init(worker_id, *, dtype):
    # A spawned interpreter otherwise converts FP64 geometries through FP32.
    torch.set_default_dtype(dtype)


def _collate_training_payload(rows):
    """Pass errors to the consumer. Worker copies never own the audit."""
    bad = []
    def reject(graph, fields):
        sample = getattr(graph, "sample_id", None) or getattr(graph, "group_id", "unknown")
        bad.append((str(sample), "non-finite input fields: " + ", ".join(fields)))
    batch = _collate_valid_atomic_data(rows, invalid_callback=reject)
    return batch, bad


def _consume_training_payload(payload, cfg, report, epoch, step, phase):
    batch, bad = payload
    for sample, message in bad:
        if not cfg.skip_bad_samples:
            raise FloatingPointError(f"{phase} sample {sample} has {message}")
        report(sample, epoch=epoch, step=step, phase=phase, reason=ValueError(message))
    return batch


def _training_loaders(train_data, val_data, cfg, device, targets, log):
    workers = min(4, os.cpu_count() or 4) if device.type == "cuda" else 0
    edge_budget = _derivative_edge_budget(cfg, targets) if device.type == "mps" else None
    streamed = isinstance(train_data, (HDF5AtomicDataDataset, CompositeAtomicDataDataset))
    thread_depth = 2 if streamed and not workers else 0
    log(f"[{_now()}] DataLoader: num_workers={workers} pin_memory=False "
        f"persistent_workers={workers > 0} prefetch_factor=2 stream_thread_prefetch={thread_depth}")

    def make(ds, shuffle):
        count = max(1, min(int(cfg.batch_size), len(ds)))
        options = dict(collate_fn=_collate_training_payload, num_workers=workers)
        if workers:
            options.update(persistent_workers=True, prefetch_factor=2,
                           worker_init_fn=functools.partial(_loader_worker_init, dtype=torch.get_default_dtype()))
        sampler = None
        if isinstance(ds, CompositeAtomicDataDataset):
            sampler = _CompositeCurriculumBatchSampler
        elif device.type == "mps" or (shuffle and cfg.balance_force_stress_batches):
            sampler = _FixedGraphBatchSampler
        if sampler is None:
            options.update(batch_size=count, shuffle=bool(shuffle and len(ds)),
                           drop_last=_drop_training_remainder(len(ds), count, shuffle))
        else:
            options["batch_sampler"] = sampler(ds, count, int(cfg.seed), cfg,
                                               shuffle=shuffle, max_edges=edge_budget)
        try:
            loader = DataLoader(ds, **options)
        except TypeError:
            options.pop("persistent_workers", None)
            options.pop("prefetch_factor", None)
            loader = DataLoader(ds, **options)
        # Never spawn accelerator workers from the HDF5 prefetch thread.
        return _ThreadPrefetchLoader(loader, depth=thread_depth) if thread_depth else loader

    return make(train_data, True), make(val_data, False)
