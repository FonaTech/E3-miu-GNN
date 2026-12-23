

def _m2d_input_structure(args, model):
    quantum = None
    declarations,archives={},{}
    if args.sample_id:
        if not args.bundle:
            raise ValueError("--sample-id requires --bundle")
        bundle = Path(args.bundle).expanduser()
        source = _m2d_source(bundle, getattr(args, "companion", None))
        path = source.ground if source is not None else bundle
        if path is None or not path.is_file():
            raise ValueError("Sample export requires an HDF5 archive with structures.")
        with h5py.File(path, "r") as h:
            ids = h["metadata/sample_id"].asstr()[:]
            query = args.sample_id
            matches = np.flatnonzero((ids == query) | (ids == "c2db:" + query))
            if len(matches) != 1:
                raise ValueError(f"Expected one ground record for {query!r}, found {len(matches)}")
            row = int(matches[0])
            a, b = h["structures/atom_ptr"][row:row+2]
            atoms = Atoms(numbers=h["structures/atomic_numbers"][a:b],
                          positions=h["structures/positions"][a:b], cell=h["structures/cell"][row],
                          pbc=h["structures/pbc"][row])
            _read_polarization_origins(h["structures"], row, a, b, declarations)
            level = h["metadata/energy_reference"].asstr()[row] if "metadata/energy_reference" in h else ""
            charge = (float(h["labels/total_charge"][row])
                      if "masks/total_charge" in h and h["masks/total_charge"][row] else None)
            sample_id = str(ids[row])
            active=getattr(model,"active_sockets",())
            optical=bool(set(active).intersection(getattr(model,"_OPTICAL_SOCKETS",tuple(_SPECTRUM_SOCKETS.values()))))
            live=_ipa_status(model)!="off" and optical
            frozen=live and model.cfg.optical_frozen_frame
            if ("band_hamiltonian" in active or live) and ("electronic" in h or "epc" in h):
                quantum=_read_quantum_record(h,row,_quantum_layout(h),mesh_only=True)
            elif optical and "electronic/band_edge_projection" in h:
                layout = _quantum_field(h["electronic"],"band_edge_projection",len(ids))
                quantum = _read_quantum_record(h,row,{"band_edge_projection":layout},mesh_only=True)
            if live or (optical and ("optical_symmetry" in h or "optical_preparation" in h)):
                if quantum is None:quantum=_QuantumRecord()
                _electronic_optical_inputs(h,row,quantum,transitions=frozen,cubature=live and not frozen,
                    pairs=frozen and model.cfg.optical_pair_model!="none")
            if optical:
                for ch, socket in _spectrum_sockets(model).items():
                    if socket not in active:continue
                    _merge_linear_metadata(declarations,_optical_observation_metadata(h,row,ch,inference=True))
                    if getattr(args,"archive_photon_grids",False):
                        name="grids/"+ch+"_energy"
                        if name in h:archives[ch]=np.asarray(h[name][:],dtype=float).reshape(-1)
    else:
        from ase.io import read as ase_read

        atoms = ase_read(str(Path(args.structure).expanduser()), index=args.frame)
        for name in ("band_edge_projection", "polarization_origins"):
            if name in atoms.arrays:
                declarations[name] = atoms.arrays[name]
        sample_id = Path(args.structure).name
        charge, level = None, ""
    if args.as_xy_slab:
        atoms.pbc = [True,True,False]
    cell = atoms.cell.array
    if not len(atoms) or not np.isfinite(atoms.positions).all() or not np.isfinite(cell).all():
        raise ValueError("Invalid structure geometry")
    periodic = cell[atoms.pbc]
    if len(periodic) and np.linalg.matrix_rank(periodic) != len(periodic):
        raise ValueError("Periodic lattice vectors must be linearly independent")
    unseen = sorted(set(map(int, atoms.numbers))-set(getattr(model, "zs", model.z_table_zs)))
    if unseen:
        raise ValueError(f"Elements outside the trained element table: {unseen}")
    charge = float(args.charge) if args.charge is not None else charge
    level = args.energy_reference or level
    p = {"sample_id":sample_id,**declarations}
    for key in ("bse_native_axis","bse_resonant_eta_ev","bse_resonant_reference","rpa_interband_only","shg_observation_gain","shg_energy_reference","shg_retarded_eta_ev","linear_retarded_eta_ev"):
        item=getattr(args,key,None)
        if item is not None:p[key]=item
    if archives:p["_photon_inputs"]=archives
    if quantum is not None:
        p["quantum_record"]=quantum
    if (_ipa_status(model)!="off" and model.cfg.optical_frozen_frame and
            (quantum is None or quantum.transitions is None)):
        raise ValueError("A frozen optical model requires --bundle and --sample-id with matching ipa_transitions")
    if charge is not None:
        if not math.isfinite(charge):
            raise ValueError("Charge must be finite")
        p["total_charge"] = charge
    config = Configuration(atomic_numbers=atoms.numbers, positions=atoms.positions, cell=cell,
                           pbc=tuple(bool(axis) for axis in atoms.pbc), properties=p,
                           property_weights={"total_charge": 1.} if charge is not None else {},
                           head=level or "Default")
    return config, sample_id


def _prediction_json_value(value):
    if isinstance(value, dict):
        return {key: _prediction_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_prediction_json_value(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def _m2d_export(path, payload, metadata):
    metadata = _prediction_json_value(metadata)
    dest = Path(path).expanduser().resolve()
    if dest.suffix not in {".json", ".npz"}:
        raise ValueError("--out must end in .json or .npz")
    if not all(np.isfinite(values).all() for values in payload.values()):
        raise FloatingPointError("Non-finite predictions")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(f".{dest.name}.{os.getpid()}.partial")
    try:
        if dest.suffix == ".npz":
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, metadata_json=np.array(json.dumps(metadata)), **payload)
        else:
            content = _prediction_json_value(payload)
            temporary.write_text(json.dumps({"metadata":metadata, **content}, indent=2, allow_nan=False)+"\n",
                                 encoding="utf-8")
        os.replace(temporary,dest)
    finally:
        temporary.unlink(missing_ok=True)
    return str(dest)


_BAND_EDGE_EXPORTS = ("band_gap_ev", "band_direct_gap_ev", "vbm_ev", "cbm_ev",
                      "band_zero_gap_logit", "band_edge_projection")
_BAND_EXPORTS = (*_BAND_OUTPUTS, "band_block_index")
_EPC_EXPORTS = (*_EPC_OUTPUTS[:-1], *_EPC_SHORT, "epc_triplet_index")


def _prediction_quantum_inputs(model, batch, args):
    """Configure the checkpoint's active sockets. Never infer occupations from test labels."""
    selected = set(getattr(args, "observable", None) or ())
    requested = selected.intersection((*_BAND_EXPORTS, *_EPC_EXPORTS))
    active = set(getattr(model, "active_sockets", ()))
    controls = _quantum_model_options({k: getattr(args, k, None) for k in
                                       ("k_path", "q_grid", "epc_ad_mode", "frohlich_metal_gate", "epc_lab_frame")})
    occupied = getattr(args, "n_occupied", None)
    fermi = getattr(args, "fermi_ev", None)
    kpoints, qpoints = getattr(args, "k_point", None), getattr(args, "q_point", None)
    ask_epc = bool(requested.intersection(_EPC_EXPORTS) or qpoints or fermi is not None or
                   controls.keys() & {"q_grid", "epc_ad_mode", "frohlich_metal_gate", "epc_lab_frame"})
    if ask_epc and "epc_socket" not in active:
        raise ValueError("The selected checkpoint does not activate epc_socket")
    if "band_hamiltonian" not in active:
        if requested or kpoints or occupied is not None or "k_path" in controls:
            raise ValueError("The selected checkpoint does not activate band_hamiltonian")
        return None
    if selected and not ask_epc and "epc_socket" in active:
        active.discard("epc_socket")
        model.set_active_sockets(active)
    records = _quantum_records(batch)
    inputs = records[0].inputs if records else {}
    axes = batch.pbc.detach().cpu().numpy().reshape(3).astype(bool)
    use_k_mesh = kpoints is None and "k_path" not in controls
    if use_k_mesh:
        kpoints = inputs.get("k_points")
    if kpoints is None:
        kpoints = _default_band_path(axes, controls.get("k_path", model.cfg.k_path))
    # Metadata uses double precision even on a float32 device.
    kpoints = np.asarray(kpoints, dtype=float).reshape(-1, 3)
    batch.k_points = torch.from_numpy(kpoints)
    occupied = _band_occupation_count(inputs.get("n_occupied", 0) if occupied is None else occupied)
    if occupied <= 0 and (getattr(args, "n_occupied", None) is not None or requested.intersection(_BAND_EDGE_EXPORTS)):
        raise ValueError("Band edges require a positive --n-occupied counting occupied eigenvectors")
    batch.n_occupied = torch.tensor([occupied])
    frame = dict(k_points=kpoints, n_occupied=occupied or None, fractional_reciprocal=True,
                 orbital_basis=_orbital_name(model.socket_modules["band_hamiltonian"].shells),
                 enable_soc=bool(model.cfg.enable_soc), complex_axis=["real", "imaginary"])
    if "epc_socket" in active:
        use_q_mesh = qpoints is None and "q_grid" not in controls
        if use_q_mesh:
            qpoints = inputs.get("q_points")
        if qpoints is None:
            qpoints = _default_phonon_grid(axes, controls.get("q_grid", model.cfg.q_grid))
        qpoints = np.asarray(qpoints, dtype=float).reshape(-1, 3)
        # Explicit external conditioning is distinct from supervised
        # labels. Mesh weights are valid only on their original grids.
        ext = {k: inputs[k] for k in ("epc_born_input", "epc_screening_input", "epc_metal_input",
                    "q_tf_inv_angstrom", "epc_dn_dmu", "temperature_k", "temperature_grid_k", "chemical_potentials_ev",
                    "scattering_bands", "phfreq_cutoff_mev", "broadening_ev", "epc_phase_origin", "epc_lab_frame",
                    "epc_range_tensor", "dynamical_quadrupole", "masses_amu") if k in inputs}
        for name, keep in (("k_weights", use_k_mesh), ("q_weights", use_q_mesh)):
            if keep and name in inputs:
                ext[name] = inputs[name]
        if fermi is not None:
            ext.pop("chemical_potentials_ev", None)
        if "temperature_grid_k" in ext:
            frame["temperature_grid_k"] = np.asarray(ext["temperature_grid_k"]).tolist()
            if "chemical_potentials_ev" in ext:
                frame["chemical_potentials_ev"] = np.asarray(ext["chemical_potentials_ev"]).tolist()
        frame["epc_conditioning"] = sorted(ext)
        batch.epc_inputs = [dict(ext, q_points=qpoints, fermi_ev=fermi)]
        batch._epc_compact = not requested.intersection((*_EPC_SHORT, "epc_triplet_index"))
        for key in ("epc_ad_mode", "frohlich_metal_gate", "epc_lab_frame"):
            if key in controls:
                setattr(model.cfg, key, controls[key])
        frame.update(q_points=qpoints, fermi_ev=fermi, realspace_source="head",
                     fermi_source=("temperature_grid" if "chemical_potentials_ev" in ext else
                                   "supplied" if fermi is not None else "midgap" if occupied else "energy_zero"),
                     bloch_source="head" if _epc_mode(model.cfg.epc_ad_mode) == "head" else "exact",
                     epc_lab_frame=bool(ext.get("epc_lab_frame", getattr(model.cfg, "epc_lab_frame", False))),
                     realspace_frame="comoving",
                     frohlich_metal_gate=model.cfg.frohlich_metal_gate is not False)
    return frame


def _prediction_quantum_export(out, frame, args, payload):
    if frame is None:
        return
    selected = set(getattr(args, "observable", None) or ())
    keys = set((*_BAND_EXPORTS, *_EPC_EXPORTS))
    if selected:
        keys.intersection_update(selected)
    if frame["n_occupied"] is None:
        keys.difference_update(_BAND_EDGE_EXPORTS)
    if keys.intersection((*_EPC_SHORT, "epc_triplet_index")) and selected:
        keys.add("epc_triplet_index")
    if keys.intersection(("H_realspace", "S_realspace", "epc_triplet_index")):
        keys.add("band_block_index")
    if keys.intersection(("g_mnnu_sq", "deformation_potential", "eliashberg_weights")):
        keys.add("phonon_freq_mev")
    for key in sorted(keys.intersection(out)):
        payload[key] = out[key].detach().cpu().numpy()
    for key in ("k_points", "q_points"):
        if key in frame:
            payload[key] = frame.pop(key)
    if selected.intersection((*_BAND_EXPORTS, *_EPC_EXPORTS))-payload.keys():
        raise ValueError("Requested quantum observable was not computed")
    frame["units"] = {k: v for k, v in {
        "H_realspace": "eV", "H_k": "eV", "eigenvalues_k": "eV", "g_mnnu_sq": "eV^2",
        "g_long_bloch": "eV/angstrom", "g_short_realspace": "eV/angstrom",
        "dS_short_realspace": "1/angstrom", "deformation_potential": "eV/(angstrom sqrt(amu))",
        "electron_linewidth": "meV", "phonon_freq_mev": "meV", "eliashberg_weights": "eV",
        "eliashberg_lambda": "1", "born_neutral": "e"}.items() if k in payload}


def _predict_optical_grids(args,config,model,device):
    """Explicit eV grids and optional recorded, channel-specific input grids."""
    wide=getattr(getattr(model,"cfg",None),"optical_frozen_frame",False) and torch.device(device).type=="cpu"
    dtype=torch.float64 if wide else torch.get_default_dtype()
    selected=set(getattr(args,"observable",None) or ()) & set(_SUPERVISED_SPECTRA)
    active=getattr(model,"active_sockets",())
    sockets=_spectrum_sockets(model)
    available = {ch for ch, socket in sockets.items()
                 if socket in active and getattr(model, "optical", None) is not None}
    disabled = sorted(selected - available)
    if disabled:
        requirements = [_FIT_SPECTRUM_SOCKETS[ch] + (" with learn_ipa_response" if ch == "ipa" else "")
                        for ch in disabled]
        raise ValueError(f"Optical channels {disabled} require a checkpoint with {requirements} enabled")
    if getattr(args,"archive_photon_grids",False):
        if not getattr(args,"sample_id",None) or any(getattr(args,k,None) is not None
                          for k in ("min_ev","max_ev","points")):
            raise ValueError("Use --archive-photon-grids with a bundle sample and no custom energy grid")
        stored=config.properties.get("_photon_inputs",{})
        use = selected or available.intersection(stored)
        if not use or selected-set(stored):
            raise ValueError("Use a sample with archived photon grids for the selected active channels")
        grids={ch:torch.as_tensor(w,dtype=dtype,device=device) for ch,w in stored.items() if ch in use}
        for name,axis in grids.items():
            if not len(axis) or not bool(torch.isfinite(axis).all() & (axis>=0.).all() & (axis[1:]>axis[:-1]).all()):
                raise ValueError(f"Invalid {name} photon grid in eV")
        return grids
    def number(name,default):
        value=getattr(args,name,None)
        return default if value is None else value
    low,high,points=float(number("min_ev",0.)),float(number("max_ev",5.)),int(number("points",251))
    if not (0.<=low<=high and math.isfinite(high) and points>=1 and (low<high or points==1)):
        raise ValueError("Use nonnegative photon energies in increasing order, or --points 1 for one energy")
    w=torch.linspace(low,high,points,dtype=dtype,device=device)
    if not bool(torch.isfinite(w).all() & (w[1:]>w[:-1]).all()):
        raise ValueError("Requested photon grid is unresolved at the checkpoint precision")
    return {ch:w for ch in sockets if ch in (selected or available)}


def _predict_optical_export(model,batch,grids,output,payload,rank):
    """Preserve physical responses. Export separate observables and provenance."""
    active=getattr(model,"active_sockets",())
    fields={}
    for ch,w in grids.items():
        key=ch+"_spectrum"
        if _spectrum_sockets(model).get(ch) not in active:
            continue
        z=output.get(key)
        if z is None or z.shape[1]!=len(w):
            raise ValueError(f"Missing {ch} spectrum on requested photon grid")
        item=dict(material=key,unit=_SPECTRUM_RANK_UNITS[ch][rank])
        if ch in ("ipa","rpa"):
            width=_linear_retarded_width(batch)
            if width is not None:
                item["linear_retarded_eta_ev"]=float(width[0])
                if ch+"_observable_spectrum" not in output:
                    raise ValueError("Missing broadened linear response")
                payload["linear_observable_dc"]=output["linear_observable_dc"].detach().cpu().numpy()
        if ch=="ipa":
            observable=output.get("ipa_observable_spectrum",z)
            item.update(interband_only=True, local_fields=False)
        elif ch=="rpa":
            inter=bool(batch.rpa_interband_only.reshape(-1)[0])
            item.update(rpa_interband_only=inter)
            if inter and "rpa_interband_spectrum" not in output:
                raise ValueError("Missing predicted interband response")
            observable=(output.get("rpa_interband_observable_spectrum",output["rpa_interband_spectrum"]) if inter
                        else output.get("rpa_observable_spectrum",z))
        elif ch=="bse":
            eta=_bse_eta(batch.bse_resonant_eta_ev.reshape(-1)[0].item())
            if eta<0.:
                eta=max(0.,_bse_eta((getattr(model,"checkpoint_metadata",None) or {}).get("bse_resonant_eta_ev",0.)))
            code=(_bse_frames(batch) or (0,))[0]
            item.update(bse_native_axis=bool(batch.bse_native_axis.reshape(-1)[0]),bse_resonant_eta_ev=eta,
                        bse_resonant_reference=_BSE_REFERENCES[code])
            if code and eta>0.:
                direct="ipa_direct_gap_ev" if code==2 else "direct_gap_ev"
                item["photon_shift_ev"]=float((output["qp_direct_gap_ev"]-output[direct]).detach().reshape(-1)[0])
            if eta>0. and "bse_observable_spectrum" not in output:
                raise ValueError("Missing predicted resonant BSE projection")
            observable=output["bse_observable_spectrum"] if eta>0. else z
        else:
            ref=_shg_axis_flags(batch.shg_energy_reference,model.cfg.shg_energy_reference,1)[0]
            item.update(shg_energy_reference="bse" if ref else "ipa",
                        shg_observation_gain=float(batch.shg_observation_gain.reshape(-1)[0]))
            pump=_shg_retarded_width(batch)
            if pump is not None:
                item["shg_retarded_eta_ev"]=float(pump[0])
                z=output["shg_observable_spectrum"]
            observable=shg_observation(z,batch,grid=w)
            rec=_quantum_records(batch)
            sampling=getattr(rec[0],"shg_sampling",None) if rec else None
            if sampling is not None:
                item.update(shg_observation="mesh-lg",shg_eta_ev=sampling.eta,
                            shg_source=sampling.frame.fingerprint)
        item["observable"]=ch+"_observable_spectrum"
        payload[item["observable"]]=observable.detach().cpu().numpy()
        fields[ch]=item
    return dict(mode=_ipa_status(model),frozen_transitions=bool(
                _ipa_status(model)!="off" and model.cfg.optical_frozen_frame),
                complex_axis=["real","imaginary"],channels=fields)


_STATIC_EXPORTS = {
    "electronic": "static_polarizability_reduced",
    "ionic": "ionic_polarizability_reduced",
    "relaxed": "relaxed_polarizability_reduced",
    "exciton_binding": "optical_binding",
}


def _prediction_sheet_targets(model, requested, rank, surface):
    selected = requested.intersection({"stress_sheet", *_SHEET_AUX_SOCKETS})
    if selected and rank != 2:
        raise ValueError(f"{sorted(selected)} require two periodic axes. Supply a sheet structure.")
    for name in sorted(selected - {"stress_sheet"}):
        socket = _SHEET_AUX_SOCKETS[name]
        if socket not in getattr(model, "active_sockets", ()):
            raise ValueError(f"{name} requires a checkpoint with {socket} enabled")
        if surface == "ground_only" and name not in model.ground_auxiliary_outputs():
            raise ValueError(f"{name} requires a Base checkpoint with w_{name} > 0")
    return selected


def _prediction_export_names(model, requested, grids, sheet):
    """Expose only active calculations, even when the native batch reserves dense output slots."""
    names = {"energy", "forces", *sheet}
    active = set(getattr(model, "active_sockets", ()))
    if active.intersection(getattr(model, "_OPTICAL_SOCKETS", ())):
        names.add("alpha_static")
        if getattr(model, "optical", None) is not None:
            names.update(("static_polarizability_reduced", "optical_prior_egap",
                          "optical_prior_metal", *_GAP_OUTPUT_FIELDS))
            for target in requested.intersection(_STATIC_EXPORTS):
                if target != "exciton_binding" or "exciton_bse" in active:
                    names.add(_STATIC_EXPORTS[target])
    for target in sorted(requested.intersection(_STATIC_EXPORTS)):
        if _STATIC_EXPORTS[target] not in names:
            socket = "exciton_bse" if target == "exciton_binding" else "static_em"
            raise ValueError(f"{target} requires a checkpoint with {socket} and the optical kernel enabled")
    names.update(ch + "_spectrum" for ch in grids)
    if "rpa" in grids:
        names.add("rpa_interband_spectrum")
    return sorted(names)


def predict_structures(args):
    """Run the active physical sockets on one structure or archive entry."""
    with _isolated_torch_runtime():
        model, device, runtime = _inference_model(
            str(args.checkpoint), getattr(args, "device", "auto"), getattr(args, "inference_dtype", "checkpoint"),
            getattr(args, "cpu_threads", None), single=True)
        mode_arg = getattr(args, "gap_threshold_mode", None)
        threshold_arg = getattr(args, "gap_fixed_threshold", None)
        mode = _gap_threshold_mode(mode_arg or ("fixed" if threshold_arg is not None else "calibrated"))
        if mode == "fixed":
            calibration = _model_gap_calibration(model)
            calibration["threshold"] = _gap_threshold(
                _train_config_default("gap_fixed_threshold") if threshold_arg is None else threshold_arg)
            _set_model_gap_calibration(model, calibration)
        config, sample = _m2d_input_structure(args, model)
        graph = AtomicData.from_config(
            config, z_table=AtomicNumberTable(model.z_table_zs),
            cutoff=float(model.cfg.r_max),
        )
        batch = _TGBatch.from_data_list([graph]).to(device)
        surface = getattr(args, "model_mode", "auto")
        if surface == "auto":
            surface, reason = checkpoint_model_mode(model)
        else:
            reason = "explicit user selection"
        runtime.update(model_mode=surface, mode_reason=reason)
        requested = set(getattr(args, "observable", None) or ())
        rank = int(PeriodicGeometry.from_batch(batch).n_periodic[0])
        sheet = _prediction_sheet_targets(model, requested, rank, surface)
        if surface == "ground_only":
            controls = ("k_point", "q_point", "k_path", "q_grid", "epc_ad_mode", "n_occupied",
                        "fermi_ev", "epc_lab_frame", "frohlich_metal_gate")
            if (requested - {"energy", "forces"} - sheet or getattr(args, "archive_photon_grids", False)
                    or any(getattr(args, name, None) is not None for name in controls)):
                missing = sorted(requested - {"energy", "forces"} - sheet)
                raise ValueError(f"Response observables {missing} require --model-mode full_coupled "
                                 "and a checkpoint with the corresponding sockets enabled")
            with torch.enable_grad():
                out = model(batch, training=False, compute_forces=True, use_response_terms=False,
                            compute_stress="stress_sheet" in sheet)
            payload = {k: out[k].detach().cpu().numpy() for k in ("energy", "forces", *sorted(sheet))}
            payload["energy"] = payload["energy"].reshape(-1)
            metadata = dict(schema=_M2D_FORMAT, inference_runtime=runtime, sample_id=sample,
                            checkpoint=str(Path(args.checkpoint).expanduser().resolve()),
                            observables=sorted(payload), dimension=rank)
            return {"output": _m2d_export(args.out, payload, metadata),
                    "sample_id": sample, "observables": sorted(payload)}
        frame = _prediction_quantum_inputs(model, batch, args)
        grids=_predict_optical_grids(args,config,model,device)
        names = _prediction_export_names(model, requested, grids, sheet)
        with torch.enable_grad():
            out = model(batch, training=False, compute_forces=True, compute_stress="stress_sheet" in sheet,
                        use_response_terms=True, optics_grids=grids)
        payload = {name: out[name].detach().cpu().numpy() for name in names if name in out}
        payload["energy"] = payload["energy"].reshape(-1)
        _prediction_quantum_export(out, frame, args, payload)
        aliases = {**_STATIC_EXPORTS, **{ch: ch + "_spectrum" for ch in grids}}
        missing = sorted(name for name in requested if aliases.get(name, name) not in payload)
        if missing:
            raise ValueError(f"Requested observables {missing} were not computed by this checkpoint")
        optics=_predict_optical_export(model,batch,grids,out,payload,rank)
        if getattr(args,"archive_photon_grids",False):
            axis={ch:w.detach().cpu().tolist() for ch,w in grids.items()}
        else:
            axis=next(iter(grids.values())).detach().cpu().tolist() if grids else []
        metadata = {
            "schema": _M2D_FORMAT,
            "inference_runtime": runtime,
            **({"quantum": frame} if frame is not None else {}),
            "sample_id": sample,
            "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
            "observables": sorted(payload),
            "photon_energy_eV":axis,"optics":optics,
            "dimension":rank,
            "gap_calibration": _model_gap_calibration(model),
        }
        return {"output": _m2d_export(args.out, payload, metadata),
                "sample_id": sample, "observables": sorted(payload)}


def predict_mixed_2d(args):
    """Compatibility entry point for existing scripts and archives."""
    warnings.warn("predict-2d is deprecated; use predict.", DeprecationWarning, stacklevel=2)
    return predict_structures(args)


def _add_quantum_arguments(parser):
    for name in _CLOSURE_MODEL_FIELDS:
        parser.add_argument("--"+name.replace("_","-"),choices=_CLOSURE_CHOICES.get(name),
                 type=float if name in ("ionic_soft_thz2","optical_pair_span_ev") else str,
                 help=_CLOSURE_DETAILS[name][1].replace("%","%%"))
    parser.add_argument("--orbital-basis", "--orbital-basis-spec", choices=_ORBITAL_CHOICES)
    parser.add_argument("--band-cutoff", type=float, help="Image-resolved hopping radius in angstroms (7.5)")
    parser.add_argument("--pes-moment-cutoff", type=float,
                        help="Optional conservative radial and angular PES radius in angstroms. Zero disables it.")
    parser.add_argument("--k-path", type=int, help="Number of k samples when the dataset supplies no path")
    parser.add_argument("--q-grid", type=int, help="Uniform q samples per periodic axis")
    parser.add_argument("--epc-ad-mode", choices=("head", "hybrid", "exact"),
                        help="Head training, hybrid with exact inference, or exact inference only")
    parser.add_argument("--epc-ewald", type=float, help="Ewald parameter in 1/angstrom^2")
    parser.add_argument("--epc-wire-radius", type=float, help="Effective transverse radius in angstroms")
    parser.add_argument("--epc-sheet-dipoles", action=argparse.BooleanOptionalAction, default=None,
                        help="Include the mirror-odd dipole term of the open-boundary sheet interaction.")
    parser.add_argument("--epc-lab-frame", action=argparse.BooleanOptionalAction, default=None,
                        help="Include the translation connection for fixed electronic coordinates. "
                             "The input epc_lab_frame flag overrides this default.")
    for key in ("enable_soc", "orthogonal_wannier", "frohlich_metal_gate", "enable_parity_split"):
        parser.add_argument("--"+key.replace("_", "-"), action=argparse.BooleanOptionalAction, default=None)
    for key in _QUANTUM_TRAIN_FIELDS:
        if key in _OPTICAL_TUNING_FLAGS:
            parser.add_argument("--"+key.replace("_","-"),action=argparse.BooleanOptionalAction,
                                default=None,help=_CLOSURE_DETAILS[key][1].replace("%","%%"))
            continue
        parser.add_argument("--"+key.replace("_", "-"), type=int if key in _QUANTUM_INTEGER_FIELDS else float,
                            help={**{k:_CLOSURE_DETAILS[k][1].replace("%","%%") for k in _CLOSURE_TRAIN_FIELDS},
                                  "band_k_samples": "Training k samples including reference edges (0 uses all)",
                                  "phonon_force_penalty": "Joint force stationarity for tagged equilibria without force labels (0 disables)",
                                  "phonon_virial_penalty": "Joint stress-free relaxed cells only, no applied pressure (0 disables)",
                                  "epc_warmup_epochs": "Band-only epochs before EPC (1 when band labels exist)",
                                  "epc_q_samples": "Sampled q count for local training labels (4, 0 uses all)",
                                  "phonon_cache_mib": "Frozen PES short-range D(q) cache per model (256 MiB, 0 disables)",
                                  "epc_anchor_interval": "Steps between Gamma anchors (16, 0 disables)"}.get(
                                      key, "Multiplier for labelled rows (auto)"))
    parser.add_argument("--strain-tangent-weight", dest="w_elastic_consistency", type=float,
                        help="Alias of --w-elastic-consistency")


def _add_elastic_train_arguments(parser):
    _add_quantum_arguments(parser)
    for key in _ELASTIC_TRAIN_FIELDS:
        default = _train_config_default(key)
        parser.add_argument("--" + key.replace("_", "-"), type=type(default),
                            choices=("auto", "clamped", "relaxed") if key == "elastic_ion_mode" else None,
                            help=f"{PARAMETER_INFO[key].purpose} (default {default})")
    parser.add_argument("--shg-energy-reference", type=_shg_reference, choices=("ipa", "bse"),
                        help="SHG photon reference, DFT vertical transitions (ipa) or QP excitons (bse)")


# Canonical destinations are the dataclass names. Both training parsers
# consume the same surface. Legacy spellings keep their original attributes.
_CLI_BACKBONE_SWITCHES = ("enable_qeq", "enable_pme", "enable_deq", "enable_d4",
                          "enable_spin", "enable_film", "enable_dmi")
_CLI_DESKTOP_MODEL = (
    "field_scale", "chem_aug_mix_max", "chem_aug_noise_std", "chem_aug_prob", "d4_functional",
    "qeq_smearing", "qeq_ew3dc", "qeq_stability_floor", "qeq_molecular_hardness_min", "qeq_gaussian_molecular",
    "qeq_hardness_min", "qeq_pme_smearing", "qeq_pme_lr_wavelength", "film_zero_field",
    "spin_cutoff", "coupling_iterations", "coupling_tol", "deq_alpha_max", "deq_damping", "deq_permanent_interactions", "deq_max_iter",
    "deq_tol", "polarizability_unit", "enable_waloss", "waloss_dim", *_CLI_BACKBONE_SWITCHES,
)
_CLI_DESKTOP_TRAIN = ("w_waloss", "waloss_diagonal_weight", "waloss_off_diagonal_weight",
                      "lr_response", "w_dipole_final", "w_polarizability_final")
_CLI_LEGACY_EXTRAS = ("energy_huber_delta", "wire_stress_huber_delta", "balance_force_stress_batches",
    "fit_energy_reference_offsets", "force_residual_scale", "stress_residual_scale", "auto_pad_2d_vacuum",
    "vacuum_padding_angstrom", "weight_decay", "ema_decay", "val_fraction")


def _add_desktop_options(parser, *, legacy):
    group = parser.add_argument_group("Model and optimization controls")
    kinds = ModelConfig.__dataclass_fields__
    fields = list(_CLI_DESKTOP_MODEL + _CLI_DESKTOP_TRAIN)
    if legacy:
        fields.extend(_CLI_LEGACY_EXTRAS)
    else:
        fields.extend(("chem_max_z", "enable_continuous_chem", "e3mu_use_parity", "e3mu_use_l3"))
        group.add_argument("--rbf-type", choices=("gaussian","trainable_gaussian","bessel"))
        group.add_argument("--lr-scheduler", choices=("flat","cosine","warmup-cosine"))
        group.add_argument("--optics-poles", "--oscillators", type=_gui_optics_poles)
    group.add_argument("--condition-charge", action=argparse.BooleanOptionalAction, default=None,
                       help="Condition short-range PES on intensive net charge Q/N (default: auto-detect)")
    group.add_argument("--stratify-force-weights", action=argparse.BooleanOptionalAction, default=None,
                       help="Decouple per-sample force-strata reweighting from force/stress batch balancing")
    for name in fields:
        default = (kinds[name].default if name in kinds else _train_config_default(name))
        options = ({"action": argparse.BooleanOptionalAction} if isinstance(default, bool)
                   else {"type": type(default) if default is not None else float})
        if name in {"deq_max_iter", "deq_tol", "coupling_tol"}:
            options["help"] = argparse.SUPPRESS
        if name == "polarizability_unit":
            options["choices"] = ("angstrom3", "atomic")
        group.add_argument("--" + name.replace("_","-"), default=None, **options)
