

class UniversalOpticalKernel(torch.nn.Module):
    """Optical poles for the static, RPA, BSE and SHG sockets.

    Static and interband RPA share positive Gram residues. BSE reweights
    those residues at independent poles. SHG has its own two-photon poles.
    Interband damping has a retarded continuum threshold. Finite-resolution
    Drude poles add the intraband response along periodic directions.
    """
    _version = 12

    def __init__(self, hidden: int, count: int = 16, q0: float = 6.0,
                 gamma_floor: float = 0.08, *, enable_drude: bool = True,
                 shg_energy_reference: str = "ipa", independent_ipa: bool = False,
                 learn_ipa_response: bool = False,
                 enable_band_optical_baseline: bool = False,
                 optical_field_model: str = "legacy", orbital_basis=None,
                 optical_mixing_rule: str = "additive", optical_band_inline: bool = False,
                 shg_virtual_moments: bool = False, ipa_modal_screening: bool = False,
                 shg_normalize_multipoles: bool = False, shg_bond_response: bool = False,
                 linear_normalize_multipoles: bool = False, optical_sum_budget: bool = False):
        super().__init__()
        self.mixing_rule = _ipa_mixing_rule(SimpleNamespace(optical_mixing_rule=optical_mixing_rule))
        self.field_model = _ipa_field_model(SimpleNamespace(optical_field_model=optical_field_model))
        if self.field_model=="transition" and not (optical_band_inline and enable_band_optical_baseline):
            raise ValueError("Transition fields require inline features and a live optical baseline")
        self.shg_energy_reference = _shg_reference(shg_energy_reference)
        self.enable_drude = enable_drude
        self.count = int(count)
        # Optional, enabled by a paired bare-response loss. Keep the
        # sampling of every pre-existing head identical with either setting.
        with torch.random.fork_rng(devices=[]):
            self.ipa_reaction = _optical_mlp(hidden, self.count+2) if learn_ipa_response or ipa_modal_screening else None
            if self.ipa_reaction is not None:
                self.ipa_reaction.register_buffer("enabled", torch.ones(()))
            self.ipa_profile = _optical_mlp(hidden,self.count) if ipa_modal_screening else None
        self.prior = UnifiedElectronicPrior(hidden, independent_ipa=independent_ipa)
        self.bank = ScaleInvariantPoleBank(hidden, self.count, q0, gamma_floor)
        self.optical_sum_budget = bool(optical_sum_budget)
        self.rank2 = UniversalRank2Residue(hidden, self.count, normalize_multipoles=linear_normalize_multipoles)
        self.rank3 = UniversalRank3Residue(hidden, self.count, normalize_multipoles=shg_normalize_multipoles,
                                          bond_response=shg_bond_response)
        self.log_nlo_scale = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("shg_collective", torch.ones(()))
        # Preserve the initialization stream of the rest of the model.
        with torch.random.fork_rng(devices=[]):
            self.ionic = IonicPolarizabilityHead(hidden)
            self.bse_bank = ScaleInvariantPoleBank(hidden, count, 1.5 * q0, gamma_floor)
            steps = torch.linspace(math.log(.06), math.log(1.40), count).exp()
            self.bse_bank.log_steps.copy_(steps.expm1().log())
            self.shg_bank = ScaleInvariantPoleBank(hidden, count, 1.25 * q0, gamma_floor)
            self.nlo_gap_power_raw = torch.nn.Parameter(torch.tensor(.5))
            self.bse_gain = _optical_mlp(hidden, count)
            self.drude_gamma = _optical_mlp(hidden, 1)
            self.drude_scale = _optical_mlp(hidden, 1)
            self.bse_gain_perp = _optical_mlp(hidden, count)
            self.attention_score = torch.nn.Linear(hidden, 4, bias=False)
            self.attention_gate = torch.nn.Parameter(torch.zeros(4))
            self.shg_drive = torch.nn.Linear(hidden, self.count)
            torch.nn.init.zeros_(self.shg_drive.weight)
            torch.nn.init.zeros_(self.shg_drive.bias)

        self.register_buffer("shg_permutation", torch.tensor(True))
        self.permuted_shg = True
        # Coupling matrices operate only on the scalar pole index.
        self.shg_virtual_mix = (torch.nn.Parameter(torch.zeros(2,self.count,self.count))
                                if shg_virtual_moments else None)
        self.contact = torch.nn.Parameter(torch.zeros(_ENVIRONMENT_WIDTH, hidden))
        self.shg_contact = torch.nn.Parameter(torch.zeros_like(self.contact))

        # Stage zero is a separate, exact legacy state. Raw zero initializes
        # a unit positive gate only after explicit residual activation.
        self.register_buffer("ipa_stage", torch.tensor(2 if enable_band_optical_baseline else 0, dtype=torch.int64))
        self.ipa_mode = _IPA_MODES[int(self.ipa_stage)]
        for key in _IPA_PARAMETERS:
            value = (torch.zeros(len(_ipa_radial_pairs(_orbital_shells(orbital_basis))),hidden+1)
                     if key=="ipa_local" else torch.zeros(()))
            if key == "ipa_mixer":
                value = torch.zeros(8, hidden+5)
            if enable_band_optical_baseline:
                self.register_parameter(key, torch.nn.Parameter(value))
            else:
                self.register_buffer(key, value)
        # Inactive models keep the v9 key set and parameter order, including
        # optimizer state. Version 10 declares the complete live bridge.
        if optical_band_inline:
            with torch.random.fork_rng(devices=[]):
                self.jdos_to_poles=torch.nn.Linear(16,self.count,bias=False)
                torch.nn.init.zeros_(self.jdos_to_poles.weight)
            self.vel_gate=torch.nn.Parameter(torch.zeros(self.count))
            self.bright_gate=torch.nn.Parameter(torch.zeros(self.count))
            self.inline_pop_gate=torch.nn.Parameter(torch.zeros(2,hidden))
            # v11 records the source used by the original attention head.
            # The new Lowdin features always use their own fixed BZ measure.
            self.register_buffer("inline_legacy_auto", torch.tensor(False))
            self.legacy_auto = False
        if not learn_ipa_response:
            self._version = 11 if optical_band_inline else 9
        if shg_virtual_moments:
            self._version = 13
        if ipa_modal_screening:
            self._version = 14

    def set_ipa_mode(self, mode):
        if mode not in _IPA_MODES:
            raise ValueError(f"Unknown optical delta mode {mode!r}")
        self.ipa_mode = mode
        self.ipa_stage.fill_(_IPA_MODES.index(mode))

    def _local_state(self, state, *, nonlinear=False):
        if getattr(state, "site_z", None) is None:
            return state, None
        s, contrast = _optical_contact(state.s, state.site_z, state.edge_r, state.cutoff, *state.edge_index,
            lambda x: scatter_sum(x, state.edge_index[0], dim_size=state.num_nodes),
            getattr(self, "contact", None), torch,
            nonlinear=getattr(self, "shg_contact", None) if nonlinear else None)
        return replace(state, s=s), contrast

    def pool(self, state):
        return self._pool_local(self._local_state(state)[0])

    def _pool_local(self, state):
        index = state.node_batch
        mean = scatter_mean(state.s, index, dim_size=state.num_graphs)
        pooled = _optical_attention(
            state.s, mean, self.attention_score(state.s), self.attention_gate,
            getattr(state, "band_edge_projection", None),
            lambda x: scatter_sum(x, index, dim_size=state.num_graphs), lambda x: x[index], torch)
        context=getattr(state,"band_inline",None)
        if context is None:
            return pooled
        return _inline_pool(state.s,pooled,context,self.inline_pop_gate,
            lambda x:scatter_sum(x,index,dim_size=state.num_graphs),lambda x:x[index],torch)

    def _upgrade_legacy_state(self, state, prefix, version=None):
        field = getattr(self, "ipa_reaction", None)
        profile = getattr(self,"ipa_profile",None)
        if (profile is not None and (version is None or version < 14)
                and prefix+"prior.gap.weight" in state
                and not any(k.startswith(prefix+"ipa_profile.") for k in state)):
            for key,value in profile.state_dict().items():
                state[prefix+"ipa_profile."+key] = (torch.zeros_like(value) if key.startswith("2.")
                                                     else value.detach().clone())
        mix = getattr(self,"shg_virtual_mix",None)
        if mix is not None and (version is None or version < 13) and prefix+"prior.gap.weight" in state:
            state.setdefault(prefix+"shg_virtual_mix",torch.zeros_like(mix))
        if (field is not None and (version is None or version < 12)
                and prefix+"prior.gap.weight" in state
                and not any(k.startswith(prefix+"ipa_reaction.") for k in state)):
            for key, value in field.state_dict().items():
                # Do not screen a previously fitted RPA spectrum a second
                # time when loading legacy weights into an expanded model.
                state[prefix+"ipa_reaction."+key] = (torch.zeros_like(value) if key=="enabled"
                                                      else value.detach().clone())
        original=not any(prefix+k in state for k in _INLINE_OPTICAL_NAMES)
        if (hasattr(self,"inline_legacy_auto") and (version is None or version<11)
                and prefix+"prior.gap.weight" in state):
            # v10 had a live bridge and already used mesh populations.
            state.setdefault(prefix+"inline_legacy_auto",self.inline_legacy_auto.new_tensor(original))
        if (hasattr(self,"jdos_to_poles") and (version is None or version<10)
                and prefix+"prior.gap.weight" in state
                and original):
            for key in _INLINE_OPTICAL_NAMES:
                state[prefix+key]=torch.zeros_like(self.get_parameter(key))
        if ((version is None or version < 9) and prefix+"ipa_stage" in state
                and prefix+"ipa_mixer" not in state):
            state[prefix+"ipa_mixer"] = torch.zeros_like(self.ipa_mixer)
        if ((version is None or version < 8) and prefix+"prior.gap.weight" in state
                and not any(prefix+key in state for key in ("ipa_stage", *_IPA_PARAMETERS))):
            for key in ("ipa_stage", *_IPA_PARAMETERS):
                state[prefix+key] = torch.zeros_like(getattr(self, key))
        # Older fits used either repeated poles or a single collective
        # incoming leg. Preserve both stored response functions exactly.
        if ((version is None or version < 7) and prefix+"prior.gap.weight" in state
                and not any(k.startswith((prefix+"shg_permutation", prefix+"shg_drive.")) for k in state)):
            state[prefix+"shg_permutation"] = torch.zeros_like(self.shg_permutation)
            for field, value in self.shg_drive.state_dict().items():
                state[prefix+"shg_drive."+field] = torch.zeros_like(value)
        if (version is None or version < 6) and prefix+"prior.gap.weight" in state:
            state.setdefault(prefix+"shg_contact", torch.zeros_like(self.shg_contact))
        if (version is None or version < 5) and prefix+"prior.gap.weight" in state:
            state.setdefault(prefix+"contact", torch.zeros_like(self.contact))
        if (version is None or version < 4) and prefix+"rank3.sym.2.weight" in state:
            state.setdefault(prefix+"rank3.radial_multiplets", torch.zeros_like(self.rank3.radial_multiplets))
            state.setdefault(prefix+"rank3.site_multiplets", torch.zeros_like(self.rank3.site_multiplets))
            state.setdefault(prefix+"rank3.mixed_multiplets", torch.zeros_like(self.rank3.mixed_multiplets))
        if ((version is None or version < 3) and prefix+"rank3.sym.2.weight" in state
                and prefix+"rank3.polar.weight" not in state and prefix+"shg_collective" not in state):
            state[prefix+"shg_collective"] = torch.zeros_like(self.shg_collective)
            state[prefix+"rank3.polar.weight"] = torch.zeros_like(self.rank3.polar.weight)
        if ((version is None or version < 2) and prefix + "prior.gap.weight" in state
                and not any(k.startswith(prefix + "attention_") for k in state)):
            state[prefix + "attention_gate"] = torch.zeros_like(self.attention_gate)
            state[prefix + "attention_score.weight"] = self.attention_score.weight.detach().clone()
        # A complete old RPA affine head identifies the schema even in plain
        # dictionaries without PyTorch's per-module version metadata.
        if prefix + "bank.head.weight" not in state or prefix + "bank.head.bias" not in state:
            return
        self.prior.migrate_legacy(state, prefix + "prior.")
        state.pop(prefix + "rank3.sym.2.bias", None)
        for name in _OPTICAL_EXTENSION_NAMES:
            stem = prefix + name
            if name == "nlo_gap_power_raw":
                state.setdefault(stem, self.nlo_gap_power_raw.detach().new_tensor(.5))
            elif not any(k.startswith(stem + ".") for k in state):
                head = getattr(self, name)
                for part, value in head.state_dict().items():
                    # A missing extension starts with unit gain or the intrinsic
                    # pole ladder, including when reloading into a trained model.
                    state[stem + "." + part] = torch.zeros_like(value) if part.startswith(("2.", "head.2.")) else value.detach()
        for name, module in self.named_modules():
            if isinstance(module, _OpticalMLP):
                module.migrate_linear(state, prefix + name + ".")

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        if hasattr(self, "ionic_delta_gate"):
            state_dict.setdefault(prefix+"ionic_delta_gate", torch.zeros_like(self.ionic_delta_gate))
        if hasattr(self, "static_delta_gate"):
            state_dict.setdefault(prefix+"static_delta_gate", torch.zeros_like(self.static_delta_gate))
        self._upgrade_legacy_state(state_dict, prefix, local_metadata.get("version"))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)
        self.permuted_shg = bool(self.shg_permutation.item())
        if hasattr(self,"inline_legacy_auto"):
            self.legacy_auto=bool(self.inline_legacy_auto.item())
        self.ipa_mode = _IPA_MODES[int(self.ipa_stage.item())]

    def ionic_alpha(self, state: BackboneState) -> torch.Tensor:
        """Extensive ionic polarizability (A^3), PSD and SO(3) covariant."""
        return self.ionic(state, self.rank2.st_basis)

    @staticmethod
    def project_increment(tensor: torch.Tensor, geometry: PeriodicGeometry) -> torch.Tensor:
        """Reduced measure of an additive polarizability increment.

        Uses the dimension map of ``project`` without the vacuum identity:
        alpha (0D, A^3), alpha/L (1D, A^2), alpha/A (2D, A) and the dielectric
        increment ``4 pi alpha / V`` (3D). Hence
        ``project(alpha_e) + project_increment(alpha_i) = project(alpha_e + alpha_i)``,
        i.e. eps_0 = eps_inf + d_eps_ionic in 3D.
        """
        measure = geometry.measure().to(tensor)
        three = 4.0 * math.pi * tensor / measure[:, None, None]
        reduced = tensor / measure[:, None, None]
        dimension = geometry.dimension[:, None, None]
        return torch.where(dimension == 3, three,
                           torch.where(dimension == 0, tensor, reduced))

    def components(self, state: BackboneState,
                   grid: Optional[torch.Tensor] = None, *, include_shg=True, anchors=None) -> Dict[str, torch.Tensor]:
        state, contrast = self._local_state(state, nonlinear=include_shg)
        pooled = self._pool_local(state)
        # Project an extensive cell oscillator strength from intensive features.
        atom_count = scatter_sum(torch.ones_like(state.s[:, 0]), state.node_batch, dim_size=state.num_graphs)
        prior = self.prior(pooled, state.geometry.dimension, return_shifts=self.ipa_mode != "off", anchors=anchors)
        prior["drude_weight"] = prior["drude_weight"] * atom_count
        context=getattr(state,"band_inline",None)
        offset=(None if context is None else
                _inline_offsets(context,self.jdos_to_poles.weight,self.bright_gate,torch))
        budget = getattr(self, "optical_sum_budget", False)
        centers, widths, dc = self.bank.geometry_and_dc(
            pooled, prior["egap"], None if budget else grid, offset=offset)
        residues2 = self.rank2(state, pooled)
        if context is not None:
            residues2=_inline_congruence(residues2,context,self.vel_gate,torch)
        capacity = effective_drude = None
        if budget:
            capacity = _electron_capacity(state.site_z, state.total_charge, pooled, state.graph_sum, torch)
            moment = _electronic_moment(centers, widths, dc, prior["egap"],
                                         prior.get("ipa_zero_gap_prob", prior["p_metal"]), residues2, torch)
            if self.enable_drude:
                scale = torch.exp(6.*torch.tanh(self.drude_scale(pooled)[:,0]/6.))
                moment = moment+(prior["drude_weight"]*scale)[:,None,None]*state.geometry.parallel
            factor = _oscillator_factor(moment, capacity, torch)
            residues2 = residues2*factor[:,None,None,None]
            if self.enable_drude:
                prior["drude_weight"] = prior["drude_weight"]*factor
                effective_drude = prior["drude_weight"]*scale
        residues3 = None
        if include_shg:
            third, base = state, pooled
            if contrast is not None:
                third = replace(state, s=state.s+contrast)
                base = pooled + scatter_mean(contrast, state.node_batch, dim_size=state.num_graphs)
            residues3 = self.rank3(third, base)
        alpha = torch.einsum("bp,bpij->bij", dc, residues2)
        field = getattr(self, "ipa_reaction", None)
        D = vertices = None
        if field is not None:
            D = _ipa_material_field(alpha, residues2, dc, atom_count, state.geometry.perpendicular,
                                    field(pooled), torch) * field.enabled
            profile = getattr(self,"ipa_profile",None)
            if profile is not None:
                vertices = _ipa_modal_vertices(residues2,dc,profile(pooled),torch)
            alpha = _ipa_modal_static(alpha,D,vertices,dc,torch)
        return {"reaction": D, "charge_vertices":vertices, "prior": prior, "pooled": pooled, "atom_count": atom_count, "centers": centers, "widths": widths,
                "rank2": residues2, "rank3": residues3, "alpha_static": alpha, "inline_offset": offset,
                "oscillator_capacity":capacity, "effective_drude":effective_drude,"pole_dc":dc}

    def project(self, tensor: torch.Tensor, geometry: PeriodicGeometry) -> torch.Tensor:
        """Map a raw extensive rank-two response to the dimension's measure.

        d=0 keeps alpha (A^3). d=1 returns the complete 3x3 linear
        polarizability density per length (A^2), and d=2 the complete sheet
        polarizability density per area (A), so radial and out-of-plane
        components survive. d=3 returns the dielectric tensor
        ``I + 4 pi alpha / V``.
        """
        measure = geometry.measure().to(tensor)
        eye = _pg_eye(tensor.dtype, tensor.device)
        three = eye + 4.0 * math.pi * tensor / measure[:, None, None]
        reduced = tensor / measure[:, None, None]
        dimension = geometry.dimension[:, None, None]
        return torch.where(dimension == 3, three,
                           torch.where(dimension == 0, tensor, reduced))

    def project_spectrum(self, spectrum: torch.Tensor,
                         geometry: PeriodicGeometry) -> torch.Tensor:
        """Apply the same dimension map to ``(B, F, 3, 3, 2)`` linear spectra.

        d=0 keeps alpha(omega). d=1 and d=2 divide the complete 3x3 tensor by
        the length or area, preserving the radial and out-of-plane response.
        d=3 maps the real part to ``I + 4 pi Re alpha / V`` and the imaginary
        part to ``4 pi Im alpha / V``.
        """
        real, imaginary = spectrum[..., 0], spectrum[..., 1]
        measure = geometry.measure().to(spectrum)
        eye = _pg_eye(spectrum.dtype, spectrum.device)
        reduced_real = real / measure[:, None, None, None]
        reduced_imag = imaginary / measure[:, None, None, None]
        dielectric_real = eye[None, None] + 4.0 * math.pi * real / measure[:, None, None, None]
        dielectric_imag = 4.0 * math.pi * imaginary / measure[:, None, None, None]
        dimension = geometry.dimension[:, None, None, None]
        return torch.stack((torch.where(dimension == 3, dielectric_real,
                                        torch.where(dimension == 0, real, reduced_real)),
                            torch.where(dimension == 3, dielectric_imag,
                                        torch.where(dimension == 0, imaginary, reduced_imag))),
                           dim=-1)

    def shg_spectra(self,state,grid,batch,components=None,*,explicit=False):
        eta = _shg_retarded_width(batch)
        if eta is not None and explicit:
            raise ValueError("SHG pump width is already defined on the explicit IPA grid")
        y = self.spectrum(state,grid,"shg",components,shg_sensor=eta,
                          shg_energy_reference=getattr(batch,"shg_energy_reference",None))
        return {"shg_spectrum":y} if eta is None else {"shg_spectrum":y[0],"shg_observable_spectrum":y[1]}

    def linear_observations(self, state, grids, components, physical, batch, *, explicit=False):
        eta=_linear_retarded_width(batch)
        if eta is None:
            return {}
        prior,pooled=components["prior"],components["pooled"]
        axes={k:torch.as_tensor(w,dtype=state.s.dtype,device=state.s.device).reshape(-1)
              for k,w in grids.items() if k in ("rpa","ipa")}
        paired=_matching_linear_grids(grids)
        ladder=(components["centers"],components["widths"],components["pole_dc"])
        banks={"rpa":ladder,"ipa":ladder}
        if "ipa" in axes and not paired and components.get("oscillator_capacity") is None:
            banks["ipa"]=self.bank.geometry_and_dc(pooled,prior["egap"],axes["ipa"],
                                                    offset=components.get("inline_offset"))
        drude=None
        if self.enable_drude and "rpa" in axes:
            strength=components.get("effective_drude")
            if strength is None:
                strength=prior["drude_weight"]*torch.exp(6.*torch.tanh(self.drude_scale(pooled)[:,0]/6.))
            gamma=.05+.25*torch.nn.functional.softplus(self.drude_gamma(pooled)[:,0])
            drude=gamma,strength,max(self.bank.gamma_floor,.02),state.geometry.parallel
        return _linear_observation_views(eta,physical,axes,banks,prior["egap"],
            prior.get("ipa_zero_gap_prob",prior["p_metal"]),components["rank2"],
            components.get("reaction"),components.get("charge_vertices"),drude,
            lambda x:self.project_spectrum(x,state.geometry),torch,paired=paired,explicit=explicit)


    def linear_spectra(self, state, grids, components):
        paired = _matching_linear_grids(grids)
        data = {}
        if "rpa" in grids:
            values = self.spectrum(state, grids["rpa"], "rpa", components,
                                   return_interband=True, return_ipa=paired)
            data["rpa_spectrum"], data["rpa_interband_spectrum"] = values[:2]
            if paired:
                data["ipa_spectrum"] = values[2]
        if "ipa" in grids and not paired:
            data["ipa_spectrum"] = self.spectrum(state, grids["ipa"], "ipa", components)
        return data

    def spectrum(self, state: BackboneState, grid: torch.Tensor,
                 channel: str,
                 components: Optional[Dict[str, torch.Tensor]] = None, *, return_interband=False,
                 bse_native_axis=None, shg_energy_reference=None, bse_observation=None,
                 ipa_baseline=None, return_ipa=False, bse_frames=None, shg_sensor=None):
        """One physical channel. Optional IPA inputs are the unprojected
        per-cell dictionaries from BandOpticalBaselineSolver, one per graph.
        Missing rows keep the pole prediction. A projected training target
        is never accepted here as an independent-particle baseline.
        """
        grid = torch.as_tensor(grid, dtype=state.s.dtype, device=state.s.device).reshape(-1)
        if components is None:
            components = self.components(state, grid, include_shg=(channel == "shg"))
        if (channel == "ipa" or return_ipa) and components.get("reaction") is None:
            raise ValueError("Bare IPA spectra require a model trained with w_ipa > 0")
        if ipa_baseline is not None and self.ipa_mode in ("residual", "joint_diff") and channel!="ipa":
            if shg_sensor is not None:
                raise ValueError("Use the transition solver width for SHG with an explicit IPA baseline")
            rows = self._ipa_rows(ipa_baseline, state.num_graphs, channel)
            values = self.spectrum(state, grid, channel, components, return_interband=channel == "rpa",
                                   bse_native_axis=bse_native_axis, shg_energy_reference=shg_energy_reference,
                                   bse_observation=bse_observation, bse_frames=bse_frames)
            observed = channel == "bse" and bse_observation is not None
            key = channel+"_spectrum"
            spectra = {key: values[0] if observed or channel == "rpa" else values}
            width = None
            if channel == "rpa":
                spectra["rpa_interband_spectrum"] = values[1]
                if self.enable_drude:
                    width = .05+.25*torch.nn.functional.softplus(self.drude_gamma(components["pooled"])[:, 0])
            if observed:
                spectra["bse_observable_spectrum"] = values[1]
            geo = state.geometry
            values = _ipa_blend(spectra, rows, geo.periodic_axes.detach().cpu().numpy().reshape(-1, 3),
                                geo.measure(), geo.parallel, {k: getattr(self, k) for k in _IPA_PARAMETERS},
                                {channel: grid}, self.ipa_mode, width, max(self.bank.gamma_floor, .02), torch,
                                components["pooled"], components["atom_count"],
                                field_model=self.field_model, mixing_rule=self.mixing_rule,
                                positions=state.positions, owner=state.node_batch,
                                context=getattr(state,"band_inline",None))
            if observed:
                return values[key], values["bse_observable_spectrum"]
            if return_interband and channel != "shg":
                return values[key], values.get("rpa_interband_spectrum")
            return values[key]
        prior = components["prior"]
        pooled = components.get("pooled")
        if pooled is None:
            pooled = self.pool(state)
        bare_only = channel == "ipa"
        if bare_only:
            channel = "rpa"
        bank = {"rpa": self.bank, "bse": self.bse_bank, "shg": self.shg_bank}[channel]
        edge = prior["egap"] if channel == "rpa" else prior["e_exciton"]
        ipa_metal = prior["p_metal"] if getattr(self.prior, "ipa_contrast", None) is None else prior["ipa_zero_gap_prob"]
        metal = ipa_metal if channel == "rpa" else prior["p_metal"]
        if channel == "shg":
            flags = _shg_axis_flags(shg_energy_reference, self.shg_energy_reference, state.num_graphs)
            use_bse = torch.as_tensor(flags, device=edge.device)
            edge = torch.where(use_bse, edge, prior["egap"])
            metal = torch.where(use_bse, metal, ipa_metal)
        if channel == "bse" and bse_native_axis is not None:
            native = torch.as_tensor(bse_native_axis, device=edge.device, dtype=torch.bool).reshape(-1)
            edge = torch.where(native, prior["bse_native_edge_ev"], edge)
        pack = components.get("packets") if channel!="bse" else None
        regular = pack is None or not pack["complete"]
        capacity = components.get("oscillator_capacity") if channel!="shg" else None
        if regular:
            centers, widths, dc = bank.geometry_and_dc(pooled, edge, None if capacity is not None else grid,
                                                       offset=components.get("inline_offset"))
        if channel in ("rpa", "bse"):
            real, imaginary = None,None
            if regular:
                real, imaginary = _causal_interband_kernel(centers, widths, dc, grid, edge, metal, torch)
            residues = components["rank2"]
            if channel == "bse":
                geometry = state.geometry
                split = ((geometry.dimension > 0) & (geometry.dimension < 3))[:, None, None]
                residues = _bse_residues(residues, self.bse_gain(pooled), self.bse_gain_perp(pooled),
                                         geometry.perpendicular * split, torch)
                if capacity is not None:
                    moment = _electronic_moment(centers, widths, dc, edge, metal, residues, torch)
                    residues = residues*_oscillator_factor(moment, capacity, torch)[:,None,None,None]
            if channel == "bse" and bse_observation is not None:
                eta = grid.new_tensor(bse_observation).reshape(-1)
                sensor = grid if bse_frames is None else _bse_resonant_grid(
                    grid, bse_frames, prior["qp_direct_gap_ev"], prior["direct_gap_ev"], prior["ipa_direct_gap_ev"], torch)
                view = _bse_observed_kernel(centers, widths, dc, sensor, edge, metal,
                                            (real, imaginary), eta, torch)
                values = torch.einsum("bfpc,bpij->bfijc", torch.stack(view, dim=-1), residues)
                observed_bse = self.project_spectrum(values, state.geometry)
            moments = None
            if regular:
                vertices = components.get("charge_vertices")
                if channel=="rpa" and not bare_only and vertices is not None:
                    moments = torch.einsum("bfpc,bpuij->bfuijc",torch.stack((real,imaginary),dim=-1),vertices)
                real = torch.einsum("bfp,bpij->bfij", real, residues)
                imaginary = torch.einsum("bfp,bpij->bfij", imaginary, residues)
            if pack is not None:
                r,i = _packet_rpa(pack,grid,torch)
                real = _packet_select(pack,r,real,torch)
                imaginary = _packet_select(pack,i,imaginary,torch)
            interband = None
            if channel == "rpa" and components.get("reaction") is not None:
                bare = torch.stack((real, imaginary), dim=-1)
                if bare_only:
                    return self.project_spectrum(bare, state.geometry)
                if return_ipa:
                    ipa_view = self.project_spectrum(bare, state.geometry)
                dressed = _ipa_material_screen(bare, components["reaction"], torch, moments)
                real, imaginary = dressed[..., 0], dressed[..., 1]
            if channel == "rpa" and return_interband:
                interband = self.project_spectrum(torch.stack((real, imaginary), dim=-1), state.geometry)
            if channel == "rpa" and getattr(self, "enable_drude", True) and bool((state.geometry.dimension > 0).any()):
                # The regularized conductor DC is defined at a fixed positive
                # imaginary frequency. Sampling the same material more finely
                # cannot change that frequency or the material relaxation rate.
                resolution = max(self.bank.gamma_floor, .02)
                gamma = .05 + .25 * torch.nn.functional.softplus(
                    self.drude_gamma(pooled)[:, 0])
                weight = components.get("effective_drude")
                if weight is None:
                    weight = prior["drude_weight"] * torch.exp(
                        6. * torch.tanh(self.drude_scale(pooled)[:, 0] / 6.))
                dr, di = _retarded_drude(grid, gamma, weight, resolution)
                parallel = state.geometry.parallel[:, None]
                real = real + dr[:, :, None, None] * parallel
                imaginary = imaginary + di[:, :, None, None] * parallel
            projected = self.project_spectrum(torch.stack((real, imaginary), dim=-1), state.geometry)
            if channel == "bse" and bse_observation is not None:
                return projected, observed_bse
            if channel == "rpa" and return_ipa:
                return projected, interband, ipa_view
            return (projected, interband) if return_interband else projected
        drive = self.shg_drive(pooled) if self.permuted_shg else None
        if shg_sensor is not None and pack is not None:
            raise ValueError("Use the native transition width in packet mode")
        def response(sensor=None):
            return _shg_pole_response(centers,widths,dc,grid,edge,metal,components["rank3"],
                                      self.shg_collective,drive,torch,sensor=sensor,mix=getattr(self,"shg_virtual_mix",None))
        tensor = response() if regular else None
        if pack is not None:
            if "multiplet" in pack:
                compact = _multiplet_shg(pack,grid,None if self.ipa_mode=="pretrain" else drive,torch)
                measure = state.geometry.measure().to(compact)
                value = (torch.exp(self.log_nlo_scale)/measure)[:,None,None,None,None,None]*compact
                if not regular:
                    return value
            else:
                compact = _packet_shg(pack,grid,components["rank3"],drive,torch)
                tensor = _packet_select(pack,compact,tensor,torch)
        measure = state.geometry.measure().to(tensor)
        scale = torch.exp(self.log_nlo_scale)
        gap_scale = _shg_gap_scale(edge, self.nlo_gap_power_raw, torch)
        prefactor = scale * (gap_scale / measure)[:, None, None, None, None, None]
        ordinary = prefactor * tensor
        if shg_sensor is not None:
            return ordinary, _shg_sensor_view(ordinary,shg_sensor,lambda a:prefactor*response(a),grid,torch)
        return _packet_select(pack,value,ordinary,torch) if pack is not None and "multiplet" in pack else ordinary

    @staticmethod
    def _ipa_rows(baseline, count, key):
        rows = [baseline] if isinstance(baseline, dict) else list(baseline)
        if len(rows) != count or any(row and key not in row for row in rows):
            raise ValueError(f"Need one solver result per graph with extensive {key}, or None")
        return [row or {} for row in rows]

    def static_alpha(self, state: BackboneState, grid: Optional[torch.Tensor] = None,
                     *, ipa_baseline=None) -> torch.Tensor:
        components = self.components(state, grid, include_shg=False)
        alpha = components["alpha_static"]
        if ipa_baseline is None or self.ipa_mode not in ("residual", "joint_diff"):
            return alpha
        rows = self._ipa_rows(ipa_baseline, state.num_graphs, "alpha")
        teacher, residual, field = _ipa_amplitudes(rows, {k: getattr(self,k) for k in _IPA_PARAMETERS},
                                                 components["pooled"], components["atom_count"], torch,
                                                 mixing_rule=self.mixing_rule)
        geo = state.geometry
        if self.field_model=="transition":
            D,_=_transition_field(rows,components["atom_count"],field,state.band_inline,torch)
        else:
            cloud = _ipa_cloud_context(self.field_model, state.positions, state.node_batch, components["atom_count"],
                 geo.periodic_axes.detach().cpu().numpy().reshape(-1,3), geo.parallel, geo.measure(), torch)
            D = _ipa_feedback(rows, components["atom_count"], field, torch, cloud=cloud)
        electronic = torch.stack([row.get("field_alpha",row.get("alpha",torch.zeros_like(a))) for row,a in zip(rows, alpha)])
        corrected = _ipa_screen_alpha(electronic, D, torch)
        return torch.stack([residual[i,0]*alpha[i]+teacher[i,0]*corrected[i]
                            if row else alpha[i] for i,row in enumerate(rows)])


SPECTRAL_S0_FLOORS = {
    **{(ch, d): value for ch in ("ipa", "rpa") for d, value in enumerate((0.05, 0.02, 0.02, 0.05))},
    **{("bse", d): value for d, value in enumerate((0.05, 0.02, 0.02, 0.05))},
    **{("shg", d): value for d, value in enumerate((0.10, 0.05, 0.05, 1.0))},
}
