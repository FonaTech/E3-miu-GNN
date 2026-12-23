

class DualLayerFieldModel(torch.nn.Module):
    """Full dual-layer model combining the ground and response branches.

    The design cleanly separates field-free energy learning from field-induced
    tensor prediction, then recombines both terms through the effective
    Hamiltonian used for energies and forces.
    """
    def __init__(self, *, z_table, atomic_energies_1d, cfg):
        super().__init__()
        self.cfg = cfg
        # Record the electrostatic convention even for raw torch state_dict().
        # Wrapped checkpoints retain the independent full ModelConfig.
        self._version = 2 if cfg.physics_revision >= 3 else 1
        self.z_table_zs = list(z_table.zs)
        offsets = np.asarray(atomic_energies_1d, dtype=float).reshape(-1)
        self.ground = UniversalL1Potential(
            z_table, cfg, offsets,
            condition_charge=bool(getattr(cfg, "condition_charge", False)),
        )
        self.response = BackupResponseModel(z_table=z_table, cfg=cfg)
        # K must already be inferred/validated before construction.  Keeping the
        # head optional preserves exact legacy checkpoint behavior and prevents
        # an untrained electronic matrix from appearing in ordinary models.
        if getattr(cfg,"enable_waloss",False):
            warnings.warn("The fixed-gauge wavefunction head is deprecated. enable_waloss is its legacy "
                          "opt-in alias. New Hamiltonians use band_hamiltonian.",DeprecationWarning,stacklevel=2)
        self.wavefunction_head = (
            WavefunctionHamiltonianHead(
                hidden=int(cfg.num_channels), dimension=int(cfg.waloss_dim)
            )
            if bool(getattr(cfg, "enable_waloss", False))
            else None
        )

    def _restore_electrostatic_convention(self, revision):
        if self.cfg.physics_revision != revision:
            self.cfg = replace(self.cfg, physics_revision=revision)
        self._version = 2 if revision >= 3 else 1
        for layer in (getattr(self, "qeq", None), getattr(self, "polarization_solver", None)):
            if layer is not None:
                layer.metric_sigma = layer.smearing if revision >= 3 else None

    def _apply(self, fn, recurse=True):
        # Shared by .double(), .float() and .to(dtype=...), never run in
        # the training forward path. A device-only move preserves buffers.
        before = getattr(getattr(self, "response", None), "st_basis", None)
        previous = getattr(before, "dtype", None)
        model = super()._apply(fn, recurse=recurse)
        if recurse and previous is not None and self.response.st_basis.dtype != previous:
            _refresh_harmonic_bases(model)
        return model

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # The v2 -> v3 change concerns periodic charge reference frames and
        # the finite direct self term. A weights-only reload must not change
        # those operators under an already trained hardness network.
        version = local_metadata.get("version")
        if self.cfg.physics_revision >= 2:
            if version in (1, 2):
                self._restore_electrostatic_convention(version+1)
            elif (version is None and self.cfg.physics_revision == 3 and
                  prefix+"optical.rank3.sym.2.weight" in state_dict and
                  prefix+"optical.rank3.site_multiplets" not in state_dict and
                  prefix+"optical.rank3.radial_multiplets" not in state_dict and
                  any(key.startswith(prefix+"ground.") for key in state_dict)):
                self._restore_electrostatic_convention(2)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def _ground_modules(self):
        return (self.ground,)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and getattr(self, "_ground_frozen", False):
            for module in self._ground_modules():
                module.eval()
        if mode and getattr(self, "_response_frozen", False):
            for module in self._response_modules():
                module.eval()
        return self

    def freeze_ground(self) -> None:
        self._ground_frozen = True
        self.ground.eval().requires_grad_(False)
        self.ground.zero_grad(set_to_none=True)

    def unfreeze_ground(self) -> None:
        self._ground_frozen = False
        self.ground.train().requires_grad_(True)

    def _response_modules(self):
        return tuple(module for module in (self.response, self.wavefunction_head) if module is not None)

    def freeze_response(self) -> None:
        self._response_frozen = True
        for module in self._response_modules():
            module.eval().requires_grad_(False)
            module.zero_grad(set_to_none=True)

    def unfreeze_response(self) -> None:
        self._response_frozen = False
        for module in self._response_modules():
            module.train().requires_grad_(True)

    def _saved_inference_mode(self, extra):
        """Carry the resolved surface across a plain checkpoint copy or rename."""
        fields = ("training_mode", "recommended_inference_mode", "loss_weights")
        if not getattr(self, "checkpoint_path", None) or any(name in (extra or {}) for name in fields):
            return extra
        values = dict(extra or {})
        values["recommended_inference_mode"] = checkpoint_model_mode(self)[0]
        stage = getattr(self, "checkpoint_metadata", {}).get("training_mode")
        if stage in ("base", "response", "joint"):
            values["training_mode"] = stage
        return values

    def save(self, path, extra=None):
        extra = self._saved_inference_mode(extra)
        ckpt = {
            "format": "e3mu_dual_layer_v2",
            "schema_version": 2,
            "model_config": asdict(self.cfg),
            "z_table_zs": list(self.z_table_zs),
            "atomic_energies": self.ground.atomic_energies.detach().cpu(),
            "ground_state_dict": self.ground.state_dict(),
            "response_state_dict": self.response.state_dict(),
            # Store the auxiliary readout explicitly in dual-layer bundles.  A
            # loader must reject enable_waloss=True when this state is absent;
            # silently reinitializing it would produce finite but meaningless H.
            "wavefunction_state_dict": (
                self.wavefunction_head.state_dict()
                if self.wavefunction_head is not None
                else None
            ),
        }
        if extra:
            safe_extra = _checkpoint_safe(extra)
            ckpt["extra"] = safe_extra
            # Keep the historical top-level metadata keys readable by older
            # evaluators while new readers use the uniform ``extra`` block.
            ckpt.update(safe_extra)
        torch.save(ckpt, path)

    @classmethod
    def load(cls, path, map_location="cpu", *, allow_unsafe_legacy: bool = False):
        try:
            main_mod = sys.modules.get("__main__")
            if main_mod is not None:
                for nm in (
                    "CosineCutoff",
                    "GaussianRBF",
                    "FastEquivariantBlock",
                    "FastEquivariantCore",
                    "BackupGroundModel",
                    "BackupResponseModel",
                    "DualLayerFieldModel",
                    "AtomicNumberTable",
                    "ModelConfig",
                ):
                    if hasattr(main_mod, nm):
                        continue
                    if nm in globals():
                        setattr(main_mod, nm, globals()[nm])
        except Exception:
            pass

        try:
            obj = torch.load(path, map_location=map_location, weights_only=True)
        except OSError:
            # A missing or unreadable file is never a serialization problem.
            raise
        except Exception as exc:
            if not allow_unsafe_legacy:
                raise ValueError(
                    "Checkpoint is not weights-only compatible. For a trusted legacy local "
                    "checkpoint, reload with allow_unsafe_legacy=True and save it again."
                ) from exc
            obj = torch.load(path, map_location=map_location, weights_only=False)

        def _finalize_loaded_model(model: "DualLayerFieldModel") -> "DualLayerFieldModel":
            """Attach non-persistent checkpoint provenance used by inference tools."""
            metadata: Dict[str, Any] = {}
            checkpoint_format = "legacy_module"
            schema_version = 0
            if isinstance(obj, dict):
                checkpoint_format = str(obj.get("format", "state_dict_bundle"))
                try:
                    schema_version = int(obj.get("schema_version", 0) or 0)
                except (TypeError, ValueError):
                    schema_version = 0
                stored_metadata = obj.get("metadata")
                if isinstance(stored_metadata, dict):
                    metadata.update(stored_metadata)
                extra = obj.get("extra")
                if isinstance(extra, dict):
                    metadata.update(extra)
                # Older dual-layer checkpoints stored these fields at top level.
                for key in (
                    "training_mode",
                    "recommended_inference_mode",
                    "loss_weights",
                    "loss_weights_basis",
                    "effective_loss_weights",
                    "joint_pes_anchor_multiplier",
                    "best_epoch",
                    "best_val_loss",
                    "validation_score",
                    "split",
                ):
                    if key in obj and key not in metadata:
                        metadata[key] = obj[key]
                _migrate_checkpoint_loss_weights(metadata)
            elif isinstance(obj, torch.nn.Module):
                # A trusted module also contains live (non-tensor) calibration.
                # It may have changed since the last saved checkpoint.
                saved = getattr(model, "checkpoint_metadata", None)
                if isinstance(saved, dict):
                    metadata.update(saved)
                    _migrate_checkpoint_loss_weights(metadata)
                old_prior = getattr(getattr(model, "optical", None), "prior", None)
                if old_prior is not None:
                    cal = dict(metadata.get("gap_calibration") or {})
                    for field in ("threshold", "temperature", "carrier_threshold"):
                        if hasattr(old_prior, field):
                            cal[field] = float(getattr(old_prior, field))
                    metadata["gap_calibration"] = cal
                if hasattr(model, "active_sockets"):
                    metadata["active_sockets"] = list(model.active_sockets)
            model.checkpoint_format = checkpoint_format
            model.checkpoint_schema_version = schema_version
            model.checkpoint_metadata = metadata
            if isinstance(obj, torch.nn.Module) and isinstance(model, DualLayerFieldModel):
                _restore_whole_interactions(model)
            if isinstance(obj, torch.nn.Module) and hasattr(model, "socket_modules"):
                # Entire-module pickles bypass state-dictionary migration.
                for part in ("qeq","polarization_solver"):
                    component = getattr(model,part,None)
                    if component is not None and not hasattr(component,"open_green"):
                        component.open_green = False
                old_dispersion = getattr(model,"d4",None)
                if old_dispersion is not None and "periodic" not in vars(old_dispersion):
                    old_dispersion.periodic,old_dispersion.mode = False,"legacy"
                sockets = model.socket_modules
                # Whole-module snapshots predate the two parameter-owning sockets.
                edge = getattr(model, "edge_readout", None)
                if edge is not None and not hasattr(edge, "enable_parity_split"):
                    edge.enable_parity_split = False
                if edge is not None and any(k not in sockets for k in ("epc_socket", "band_hamiltonian")):
                    h = int(model.cfg.num_channels)
                    for key in ("epc_socket", "band_hamiltonian"):
                        if key not in sockets:
                            with _temporary_default_dtype(edge.scalar[0].weight.dtype):
                                added = (ElectronPhononSocket(h, model.cfg) if key == "epc_socket" else
                                         BandHamiltonianSocket(h, model.cfg, model.ground.core, edge))
                            sockets[key] = added.to(edge.scalar[0].weight).train(model.training)
                    model.sockets = SocketRegistry(sockets[k] if k in ("epc_socket", "band_hamiltonian")
                                                   else model.sockets.get(k) for k in model.sockets.ids())
                    for key in ("epc_socket", "band_hamiltonian"):
                        if key not in model.sockets:
                            model.sockets.register(sockets[key])
                kernel = sockets["elastic_mechanics"].kernel if "elastic_mechanics" in sockets else None
                if kernel is not None and not hasattr(kernel, "l2_delta"):
                    with torch.random.fork_rng(devices=[]):
                        kernel.l2_delta = torch.nn.Linear(kernel.hidden, kernel.hidden).to(kernel.l2_mix)
                    torch.nn.init.zeros_(kernel.l2_delta.weight)
                    torch.nn.init.zeros_(kernel.l2_delta.bias)
                    kernel.l2_delta.requires_grad_(kernel.l2_mix.requires_grad).train(kernel.training)
                if "static_em" in sockets:
                    static = sockets["static_em"]
                    static.load_state_dict(dict(static.state_dict()), strict=True)
            optical = getattr(model, "optical", None)
            if optical is not None:
                if isinstance(optical.bank.head, torch.nn.Linear):
                    # Trusted whole-module pickles bypass state-dictionary hooks on deserialization.
                    with torch.random.fork_rng(devices=[]):
                        upgraded = UniversalOpticalKernel(optical.bank.head.in_features, optical.count,
                            enable_drude=getattr(optical, "enable_drude", True)).to(optical.bank.head.weight)
                    upgraded.load_state_dict(dict(optical.state_dict()), strict=False)
                    upgraded.train(optical.training)
                    for name in model.sockets.ids():
                        socket = model.sockets.get(name)
                        if getattr(socket, "_optical_ref", None) is optical:
                            object.__setattr__(socket, "_optical_ref", upgraded)
                    model.optical = upgraded
                if not hasattr(model.optical, "attention_gate"):
                    opt = model.optical
                    with torch.random.fork_rng(devices=[]):
                        opt.attention_score = torch.nn.Linear(opt.prior.gap.in_features, 4, bias=False).to(opt.prior.gap.weight)
                        opt.attention_gate = torch.nn.Parameter(opt.prior.gap.weight.new_zeros(4))
                    opt.shg_energy_reference = "ipa"
                r3 = model.optical.rank3
                for name, shape in (("radial_multiplets", (2, r3.count, 5, r3.hidden)),
                                    ("site_multiplets", (2, r3.count, r3.hidden+1)),
                                    ("mixed_multiplets", (r3.count, 6, r3.hidden+1))):
                    if not hasattr(r3, name):
                        like = r3.sym[-1].weight
                        setattr(r3, name, torch.nn.Parameter(like.new_zeros(shape), requires_grad=like.requires_grad))
                ionic = getattr(model.optical, "ionic", None)
                if ionic is not None and not hasattr(ionic, "internal_modes"):
                    ionic.register_buffer("internal_modes", ionic.log_scale.new_zeros((), dtype=torch.bool))
                    ionic.project_internal = False
                prior = model.optical.prior
                if not hasattr(prior, "gap_axis_increment"):
                    prior.register_buffer("gap_axis_increment", prior.gap.weight.new_zeros((), dtype=torch.bool))
                    prior.split_axis = False
                if not hasattr(prior, "direct_gap"):  # whole-module serialization predates v3
                    for name in UnifiedElectronicPrior._transition_heads:
                        head = copy.deepcopy(prior.fundamental_gap_pos)
                        if name != "direct_gap":
                            torch.nn.init.zeros_(head.weight)
                            torch.nn.init.zeros_(head.bias)
                        setattr(prior, name, head)
                # Pre-split files used the last classification threshold for both
                # physical gates. Preserve those outputs on first load, then
                # persist an independent immutable-by-validation carrier value.
                calibration = dict(metadata.get("gap_calibration") or {})
                calibration.setdefault("carrier_threshold", calibration.get("threshold", .5))
                prior.set_calibration(calibration)
            if isinstance(obj, torch.nn.Module) and isinstance(model, DualLayerFieldModel):
                _restore_whole_response_extensions(model)
            model.checkpoint_path = str(Path(path).expanduser().resolve())
            sockets = metadata.get("active_sockets")
            if sockets and hasattr(model, "set_active_sockets"):
                known = set(model.sockets.ids())
                model.set_active_sockets([
                    str(name) for name in sockets if str(name) in known
                ])
            enabled = metadata.get("ground_auxiliary_outputs")
            if enabled is not None and hasattr(model, "ground_auxiliary_outputs"):
                if not isinstance(enabled, (tuple, list)) or any(name not in _SHEET_AUX_SOCKETS for name in enabled):
                    raise ValueError("Invalid ground_auxiliary_outputs in checkpoint")
                model._ground_auxiliary_outputs = frozenset(enabled)
                model._ground_auxiliary_heads = bool(enabled)
            return model

        def construction_dtype(state):
            # load_state_dict copies into the destination dtype. Calling
            # .double() afterwards cannot recover rounded FP64 coefficients.
            if any(torch.is_tensor(v) and v.dtype == torch.float64 and str(k).endswith(".weight")
                   for k, v in state.items()):
                return torch.float64
            return torch.get_default_dtype()

        if isinstance(obj, dict) and obj.get("format") == "e3mu_mixed_granularity_v1":
            cfg_values = {
                k: v for k, v in obj["model_config"].items()
                if k in ModelConfig.__dataclass_fields__
            }
            cfg_values.setdefault("d4_periodic_mode", "legacy")
            cfg_values.setdefault("physics_revision", 1)
            cfg_values.setdefault("periodic_charge_displacement", True)
            cfg_values.setdefault("periodic_charge_flow", False)
            cfg_values.setdefault("qeq_gaussian_pme", False)
            cfg_values.setdefault("qeq_gaussian_molecular", False)
            cfg_values.setdefault("qeq_molecular_hardness_min", cfg_values.get("qeq_hardness_min", .25))
            cfg_values.setdefault("film_zero_field", False)
            cfg_values.setdefault("cutoff_c2", False)
            cfg_values.setdefault("dmi_exchange_odd", False)
            cfg_values.setdefault("scp_tensor", False)
            cfg_values.setdefault("deq_permanent_interactions", False)
            cfg_values.setdefault("epc_sheet_dipoles", False)
            cfg = ModelConfig(**cfg_values)
            z_table = AtomicNumberTable(obj["z_table_zs"])
            with _temporary_default_dtype(construction_dtype(obj["state_dict"])):
                ae = torch.as_tensor(obj["atomic_energies"]).detach().cpu().numpy().reshape(-1)
                model = MixedGranularityE3GNN(
                    z_table=z_table, atomic_energies_1d=ae, cfg=cfg
                )
            mapped, renamed, dropped = unified_state_mapping(
                obj["state_dict"], "e3mu_mixed_granularity_v1")
            model.optical._upgrade_legacy_state(mapped, "optical.")
            own = model.state_dict()
            _check_quantum_checkpoint(model, mapped, own)
            if _POSITION_FIT_KEY in mapped:
                own[_POSITION_FIT_KEY]=mapped[_POSITION_FIT_KEY]
            accepted = {key: value for key, value in mapped.items()
                        if key in own and tuple(own[key].shape) == tuple(value.shape)}
            incompatible = model.load_state_dict(accepted, strict=False)
            if (obj.get("metadata") or {}).get("electric_position")!=model.optical_position_sha256:
                raise ValueError("Missing or inconsistent bound electric position state")
            model.migration_report = {
                "format": "e3mu_mixed_granularity_v1",
                "mapped": len(accepted), "dropped": dropped, "renamed": renamed,
                "missing": sorted(incompatible.missing_keys),
            }
            return _finalize_loaded_model(model)

        # 1) Native checkpoint dict (preferred)
        if isinstance(obj, dict) and obj.get("format") in ("e3mu_dual_layer", "e3mu_dual_layer_v2"):
            _mc = {k: v for k, v in obj["model_config"].items()
                   if k in ModelConfig.__dataclass_fields__}
            _mc.setdefault("d4_periodic_mode", "legacy")
            _mc.setdefault("physics_revision", 1)
            _mc.setdefault("periodic_charge_displacement", True)
            _mc.setdefault("periodic_charge_flow", False)
            _mc.setdefault("qeq_gaussian_pme", False)
            _mc.setdefault("qeq_gaussian_molecular", False)
            _mc.setdefault("qeq_molecular_hardness_min", _mc.get("qeq_hardness_min", .25))
            _mc.setdefault("film_zero_field", False)
            _mc.setdefault("cutoff_c2", False)
            _mc.setdefault("dmi_exchange_odd", False)
            _mc.setdefault("scp_tensor", False)
            _mc.setdefault("deq_permanent_interactions", False)
            _mc.setdefault("epc_sheet_dipoles", False)
            cfg = ModelConfig(**_mc)
            z_table = AtomicNumberTable(obj["z_table_zs"])
            with _temporary_default_dtype(construction_dtype(obj["ground_state_dict"])):
                ae = np.asarray(torch.as_tensor(obj["atomic_energies"]).cpu(), dtype=float).reshape(-1)
                model = cls(z_table=z_table, atomic_energies_1d=ae, cfg=cfg)
            merged: Dict[str, torch.Tensor] = {}
            for key, value in obj["ground_state_dict"].items():
                merged[key if key.startswith("ground.") else "ground." + key] = value
            for key, value in obj["response_state_dict"].items():
                merged[key if key.startswith("response.") else "response." + key] = value
            mapped, renamed, dropped = unified_state_mapping(merged, "split_state_dict")
            own = model.state_dict()
            accepted = {key: value for key, value in mapped.items()
                        if key in own and tuple(own[key].shape) == tuple(value.shape)}
            model.load_state_dict(accepted, strict=False)
            model.migration_report = {
                "format": "split_state_dict", "mapped": len(accepted),
                "dropped": dropped, "renamed": renamed,
                "missing": sorted(set(own) - set(accepted)),
            }
            wavefunction_state = obj.get("wavefunction_state_dict")
            if model.wavefunction_head is not None:
                if not isinstance(wavefunction_state, dict):
                    raise ValueError(
                        "WALoss checkpoint enables the electronic Hamiltonian "
                        "head but has no wavefunction_state_dict"
                    )
                model.wavefunction_head.load_state_dict(wavefunction_state)
            return _finalize_loaded_model(model)

        # 1b) Load the ground-state weights of an e3mu-mixed-2d-v1 model.
        # Its optical pole parameters belong to an earlier response basis.
        # The loader reports those keys and transfers only the compatible
        # features to the shared representation.
        if isinstance(obj, dict) and obj.get("format") == _M2D_FORMAT:
            cfg_values = {
                key: value for key, value in (obj.get("model_config") or {}).items()
                if key in ModelConfig.__dataclass_fields__
            }
            cfg_values.setdefault("d4_periodic_mode", "legacy")
            cfg_values.setdefault("physics_revision", 1)
            cfg_values.setdefault("periodic_charge_displacement", True)
            cfg_values.setdefault("periodic_charge_flow", False)
            cfg_values.setdefault("qeq_gaussian_pme", False)
            cfg_values.setdefault("qeq_gaussian_molecular", False)
            cfg_values.setdefault("qeq_molecular_hardness_min", cfg_values.get("qeq_hardness_min", .25))
            cfg_values.setdefault("film_zero_field", False)
            cfg_values.setdefault("cutoff_c2", False)
            cfg_values.setdefault("dmi_exchange_odd", False)
            cfg_values.setdefault("scp_tensor", False)
            cfg_values.setdefault("deq_permanent_interactions", False)
            cfg_values.setdefault("epc_sheet_dipoles", False)
            zs = obj.get("zs")
            if not isinstance(zs, (list, tuple)) or not zs:
                raise ValueError("e3mu-mixed-2d-v1 checkpoint missing zs; cannot reconstruct model.")
            state = obj.get("state_dict")
            if not isinstance(state, dict):
                raise ValueError("e3mu-mixed-2d-v1 checkpoint missing state_dict.")
            mapped, renamed, dropped = unified_state_mapping(state, _M2D_FORMAT)
            offsets = mapped.get("ground.atomic_energies")
            reference_offsets = None
            if offsets is None:
                table = mapped.get("ground.atomic_offsets")
                if table is None:
                    table = obj.get("atomic_energies")
                if table is not None:
                    table = np.asarray(torch.as_tensor(table).detach().cpu().numpy(), dtype=float)
                    if table.ndim == 2 and table.size:
                        references = list(obj.get("references") or ())
                        offsets = table[0]
                        if references and len(references) == table.shape[0]:
                            reference_offsets = {
                                str(reference): {
                                    str(int(z)): float(value)
                                    for z, value in zip(zs, row)
                                }
                                for reference, row in zip(references, table)
                            }
                    else:
                        offsets = table
            if offsets is None:
                offsets = np.zeros((len(zs),), dtype=float)
            if reference_offsets:
                cfg_values["energy_reference_offsets"] = reference_offsets
            cfg = ModelConfig(**cfg_values)
            offsets = np.asarray(torch.as_tensor(offsets).detach().cpu().numpy(),
                                 dtype=float).reshape(-1)
            if offsets.size != len(zs):
                raise ValueError(
                    "e3mu-mixed-2d-v1 atomic energies do not match its zs table")
            with _m2d_dtype(str(getattr(cfg, "dtype", "float32"))):
                model = MixedGranularityE3GNN(
                    z_table=AtomicNumberTable(list(zs)),
                    atomic_energies_1d=offsets, cfg=cfg)
            own = model.state_dict()
            accepted, mismatched = {}, []
            for key, value in mapped.items():
                if key in own and tuple(own[key].shape) == tuple(value.shape):
                    accepted[key] = value
                elif key in own:
                    mismatched.append(key)
            model.load_state_dict(accepted, strict=False)
            model.migration_report = {
                "format": _M2D_FORMAT,
                "mapped": len(accepted),
                "dropped": dropped,
                "renamed": renamed,
                "shape_mismatch": mismatched,
                "missing": sorted(set(own) - set(accepted)),
                "retired_layers": list(obj.get("active_layers") or ()),
            }
            model = _finalize_loaded_model(model)
            legacy_metadata = obj.get("metadata")
            if isinstance(legacy_metadata, dict):
                model.checkpoint_metadata = {
                    **legacy_metadata, **model.checkpoint_metadata}
            model.trained_labels = set(obj.get("trained_labels") or ())
            model.trained_energy_references = set(
                obj.get("trained_energy_references") or ())
            return model

        # 2) Backup .pth fallback: state_dict bundle
        if isinstance(obj, dict) and ("state_dict" in obj):
            sd = obj.get("state_dict", None)
            if not isinstance(sd, dict):
                raise ValueError("Invalid state_dict bundle (state_dict must be a dict).")
            cfg_d = obj.get("model_config", None)
            cfg_values = (
                {
                    key: value
                    for key, value in cfg_d.items()
                    if key in ModelConfig.__dataclass_fields__
                }
                if isinstance(cfg_d, dict)
                else {}
            )
            cfg_values.setdefault("d4_periodic_mode", "legacy")
            cfg_values.setdefault("physics_revision", 1)
            cfg_values.setdefault("periodic_charge_displacement", True)
            cfg_values.setdefault("periodic_charge_flow", False)
            cfg_values.setdefault("qeq_gaussian_pme", False)
            cfg_values.setdefault("qeq_gaussian_molecular", False)
            cfg_values.setdefault("qeq_molecular_hardness_min", cfg_values.get("qeq_hardness_min", .25))
            cfg_values.setdefault("film_zero_field", False)
            cfg_values.setdefault("cutoff_c2", False)
            cfg_values.setdefault("dmi_exchange_odd", False)
            cfg_values.setdefault("scp_tensor", False)
            cfg_values.setdefault("deq_permanent_interactions", False)
            cfg_values.setdefault("epc_sheet_dipoles", False)
            cfg = ModelConfig(**cfg_values)
            zs = obj.get("z_table_zs", None)
            if not isinstance(zs, (list, tuple)) or not zs:
                raise ValueError("state_dict bundle missing z_table_zs; cannot reconstruct model.")
            if sd and all(str(name).startswith("module.") for name in sd):
                sd = {str(name)[7:]: value for name, value in sd.items()}
            ae_t = sd.get("ground.atomic_energies", obj.get("atomic_energies"))
            if ae_t is None:
                raise ValueError("state_dict bundle missing ground.atomic_energies; cannot reconstruct model.")
            ae = np.asarray(torch.as_tensor(ae_t).detach().cpu().numpy(), dtype=float).reshape(-1)
            mixed_state_prefixes = (
                "qeq.", "polarization_solver.", "d4.", "spin_layer.", "optical.",
            )
            model_class = (
                MixedGranularityE3GNN
                if _model_uses_mixed_granularity(cfg)
                or any(str(name).startswith(mixed_state_prefixes) for name in sd)
                else cls
            )
            with _temporary_default_dtype(construction_dtype(sd)):
                model = model_class(
                    z_table=AtomicNumberTable(zs), atomic_energies_1d=ae, cfg=cfg
                )
            if hasattr(model, "socket_modules"):
                _check_quantum_checkpoint(model, sd, model.state_dict())
            incompatible = model.load_state_dict(sd, strict=False)
            if bool(getattr(cfg, "enable_waloss", False)) and any(
                str(name).startswith("wavefunction_head.")
                for name in incompatible.missing_keys
            ):
                raise ValueError(
                    "state_dict bundle enables WALoss but is missing electronic "
                    "Hamiltonian-head parameters"
                )
            return _finalize_loaded_model(model)

        # 3) Pickled full model object (.pth): return directly
        if isinstance(obj, cls):
            return _finalize_loaded_model(obj)
        if isinstance(obj, torch.nn.Module) and hasattr(obj, "ground") and hasattr(obj, "response"):
            return _finalize_loaded_model(obj)

        raise ValueError(f"Unrecognized model file format: {path}")

    def forward(
        self,
        batch,
        *,
        training: Optional[bool] = None,
        compute_forces: bool = True,
        compute_stress: bool = False,
        compute_bec: bool = False,
        compute_piezoelectric: bool = False,
        compute_stress_components: bool = False,
        compute_magnetoelastic: bool = False,
        use_response_terms: bool = True,
        retain_graph: bool = False,
        use_response: Optional[bool] = None,
    ):
        """Assemble the effective Hamiltonian and derive observables.

        Workflow:
            1. Predict the field-free energy ``E_PES`` from the ground branch.
            2. Predict partial charges, atomic dipoles, and polarizability from
               the response branch.
            3. Build the field-dependent correction
               ``E_resp = -mu.E - 0.5 E^T alpha E``.
            4. Differentiate the total energy to obtain conservative forces.

        Returns:
            Dictionary containing total energy, forces, dipole, and
            polarizability for each graph in the batch.  When configured, it
            also contains an auxiliary ``orbital_hamiltonian``; that matrix is
            supervised by WALoss but is not a term in ``e_total``.
        """
        _engine_out = _mlx_forward(self, batch, dict(
            training=training,
            compute_forces=compute_forces,
            compute_stress=compute_stress,
            compute_bec=compute_bec,
            compute_piezoelectric=compute_piezoelectric,
            compute_stress_components=compute_stress_components,
            compute_magnetoelastic=compute_magnetoelastic,
            use_response_terms=use_response_terms,
            retain_graph=retain_graph,
            use_response=use_response,
        ))
        if _engine_out is not None:
            return _engine_out
        if training is None:
            training = bool(self.training)
        if use_response is not None:
            use_response_terms = bool(use_response)

        geometry = _prepare_differentiable_geometry(
            batch,
            compute_forces=bool(compute_forces),
            compute_bec=bool(compute_bec),
            compute_stress=bool(compute_stress),
            compute_piezoelectric=bool(compute_piezoelectric),
            compute_stress_components=bool(compute_stress_components),
            include_sheet=bool(compute_stress or compute_piezoelectric
                               or compute_stress_components),
        )
        batch = geometry.batch
        try:
            state = self.ground.core.forward_state(batch)
            e_pes = self.ground(batch, state=state)["energy"]
            num_graphs = int(batch.ptr.numel() - 1)
            mu = torch.zeros(
                (num_graphs, 3), dtype=batch.positions.dtype, device=batch.positions.device
            )
            alpha = torch.zeros(
                (num_graphs, 3, 3),
                dtype=batch.positions.dtype,
                device=batch.positions.device,
            )
            q = torch.zeros(
                (batch.positions.shape[0],),
                dtype=batch.positions.dtype,
                device=batch.positions.device,
            )
            atomic_dipoles = torch.zeros_like(batch.positions)
            atomic_polarizability = torch.zeros(
                (batch.positions.shape[0], 3, 3),
                dtype=batch.positions.dtype,
                device=batch.positions.device,
            )
            mu_permanent = torch.zeros_like(mu)
            # Keep a stable output schema even when Base/label-aware routing
            # disables Response terms.  This tensor is padding, not a prediction;
            # WALoss masks are zero on such graphs and public ground-only
            # inference refuses requests for this property.
            orbital_hamiltonian = torch.zeros(
                (num_graphs, int(getattr(self.cfg, "waloss_dim", 0)),
                 int(getattr(self.cfg, "waloss_dim", 0))),
                dtype=batch.positions.dtype,
                device=batch.positions.device,
            )
            field = _batch_field(batch, num_graphs) * float(self.cfg.field_scale)
            alpha_factor = (
                ALPHA_VOLUME_TO_EV_PER_FIELD2
                if str(getattr(self.cfg, "polarizability_unit", "angstrom3")).lower()
                == "angstrom3"
                else 1.0
            )

            if use_response_terms:
                response_components = self.response.forward_components(batch, state)
                if self.wavefunction_head is not None:
                    # H_pred depends on shared Response features, but it is not
                    # inserted into e_total.  Its only training route is the
                    # observable-level WALoss evaluated after this forward pass.
                    orbital_hamiltonian = self.wavefunction_head(
                        response_components["scalar_features"],
                        batch.batch,
                        num_graphs,
                    )
                q = response_components["raw_charges"]
                atomic_dipoles = response_components["atomic_dipoles"]
                atomic_polarizability = response_components[
                    "atomic_polarizability"
                ]
                alpha = response_components["polarizability"]
                total_charge = _batch_total_charge(
                    batch, num_graphs, batch.positions.dtype
                )
                n_atoms_g = scatter_sum(
                    torch.ones_like(q), batch.batch, dim_size=num_graphs
                )
                q_sum_g = scatter_sum(q, batch.batch, dim_size=num_graphs)
                q = q - (
                    (q_sum_g - total_charge) / n_atoms_g.clamp(min=1.0)
                )[batch.batch]
                mu_atomic = scatter_sum(
                    atomic_dipoles, batch.batch, dim_size=num_graphs
                )
                rel = _electric_charge_coordinates(batch, num_graphs, self.cfg.periodic_charge_displacement)
                mu_charge = scatter_sum(rel * q.unsqueeze(-1), batch.batch, dim_size=num_graphs)
                mu_permanent = mu_atomic + mu_charge
                # The reported dipole is -dE/dE_field. The former implementation
                # used alpha in the energy but omitted the corresponding alpha.E
                # induced dipole from the observable.
                mu_induced = alpha_factor * torch.einsum(
                    "bij,bj->bi", alpha, field
                )
                field_scale = float(self.cfg.field_scale)
                mu = field_scale * (mu_permanent + mu_induced)
                e_resp = -torch.sum(mu_permanent * field, dim=-1)
                e_resp = e_resp - 0.5 * alpha_factor * torch.einsum(
                    "bi,bij,bj->b", field, alpha, field
                )
                alpha = field_scale ** 2 * alpha
            else:
                e_resp = torch.zeros_like(e_pes)

            e_total = e_pes + e_resp
            bec = torch.zeros(
                (batch.positions.shape[0], 3, 3),
                dtype=batch.positions.dtype,
                device=batch.positions.device,
            )
            if compute_bec and use_response_terms and mu.requires_grad:
                bec_rows: List[torch.Tensor] = []
                for component in range(3):
                    derivative = torch.autograd.grad(
                        mu[:, component].sum(),
                        geometry.base_positions,
                        create_graph=bool(training),
                        retain_graph=True,
                        allow_unused=True,
                    )[0]
                    bec_rows.append(
                        derivative
                        if derivative is not None
                        else torch.zeros_like(geometry.base_positions)
                    )
                bec = torch.stack(bec_rows, dim=1)
            piezoelectric = (
                _piezoelectric_from_dipole(
                    mu, geometry, training=bool(training)
                )
                if compute_piezoelectric
                else torch.zeros(
                    (num_graphs, 3, 3, 3),
                    dtype=batch.positions.dtype,
                    device=batch.positions.device,
                )
            )

            forces, stress, stress_sheet, stress_wire = _conservative_geometry_derivatives(
                e_total,
                geometry,
                training=bool(training),
                compute_forces=bool(compute_forces),
                compute_stress=bool(compute_stress),
                retain_graph=bool(retain_graph or compute_stress_components),
            )
            zero_stress = torch.zeros_like(stress)
            if compute_stress_components:
                stress_l1 = _stress_from_energy_component(
                    e_pes, geometry, training=bool(training)
                )
                stress_l2 = _stress_from_energy_component(
                    e_resp, geometry, training=bool(training)
                )
            else:
                stress_l1 = zero_stress
                stress_l2 = zero_stress
            result = {
                "energy": e_total,
                "forces": forces,
                "stress": stress,
                "stress_sheet": stress_sheet,
                "stress_wire": stress_wire,
                "stress_l1": stress_l1,
                "stress_l2": stress_l2,
                "stress_l3": zero_stress,
                "stress_dispersion": zero_stress,
                "magnetoelastic_stress": zero_stress,
                "dipole": mu,
                "polarizability": alpha,
                "charges": q,
                "atomic_dipoles": atomic_dipoles,
                "atomic_polarizability": atomic_polarizability,
                "bec": bec,
                "piezoelectric": piezoelectric,
                "orbital_hamiltonian": orbital_hamiltonian,
            }
        finally:
            geometry.restore(batch)
        return result
