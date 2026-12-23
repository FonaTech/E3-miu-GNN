

def _mlx_elastic_forward(ctx: _MLXCtx, geo: _MLXGeometry,
                         features: Dict[str, mx.array], cells) -> Dict[str, mx.array]:
    """MLX mirror of ``ElasticTensorKernel.forward`` for the mixed model.

    The L=0/L=2 amplitudes sum over atoms and the L=4 harmonic over edges, then
    the assembled tensor is projected onto the periodic subspace and divided by
    the conjugate measure, so a supercell carries the same elastic constants.
    """
    P, X, dtype = ctx.P, ctx.X, ctx.dtype
    B = X.n_graphs
    spec = ctx.spec.ground
    prefix = "socket_modules.elastic_mechanics.kernel"
    s, t2 = features["s"], features["t2"]
    basis = P.get(prefix + ".st_basis", ctx.st_basis)
    cutoff = _mlx_core_cutoff(geo, spec)
    edge_s, _, _ = _mlx_ground_bonds(ctx,geo,features,cutoff)

    l2_weights = _mlx_mlp(P, prefix+".l2_channel", X.graph_seg.mean(s))
    amplitude0, amplitude1, x, z = _elastic_irreps(
        _mlx_mlp(P,prefix+".scalar",s), _mlx_linear(P,prefix+".l2_atom",s),
        _mlx_linear(P,prefix+".l2_delta",s), t2, P[prefix+".l2_mix"], basis, X.graph_seg.sum, mx)
    eye = mx.eye(3,dtype=dtype)

    edge_weight = _mlx_mlp(P, prefix + ".l4_edge", edge_s)[:, 0] * cutoff
    harmonic = _mlx_harmonic_l4(geo.readout_axis()) * edge_weight[:, None, None, None, None]
    # Edge owners are sorted by atom, atoms by graph. Compose the two
    # CSR pointers instead of racing one atomic add per edge and entry.
    rows = harmonic.reshape(harmonic.shape[0], 81)
    if rows.shape[0] and getattr(_MLX_MAPPED_DERIVATIVE, "active", False):
        y = _mlx_segments(X.batch_np[X.src_np], B, dtype).sum(rows)
    elif rows.shape[0] and _mlx_uses_kernel(rows):
        ptr = mx.take(X.edge_seg.ptr, X.graph_seg.ptr, axis=0)
        y = _mlx_csr_segment_sum(rows, ptr, X.edge_graph)
    else:
        y = mx.zeros((B, 81), dtype=dtype).at[X.edge_graph].add(rows)
    y = y.reshape(B, 3, 3, 3, 3)

    parallel,u,v,measure,dimensions = _mlx_periodic_geometry(ctx,cells,geo)
    sheet = mx.array((dimensions==2).astype(_mlx_np_dtype(dtype)),dtype=dtype)
    return _elastic_cartesian(amplitude0,amplitude1,l2_weights,x,z,y,eye,parallel,measure,u,v,sheet,mx)


def _mlx_domain_and_spin(ctx, geo, comps, pos, cells, spins, field, flags: _MLXMixedFlags, act_d, act_s,
                         features=None):
    X, spec = ctx.X, ctx.spec
    B = X.n_graphs
    dtype = ctx.dtype
    zero_graph = mx.zeros((B,), dtype=dtype)
    def solve_domain():
        if flags.use_domain and spec.qeq is not None:
            domain = _mlx_qeq_forward(ctx, comps["chi"], comps["hardness"], pos, cells, field, X.total_charge)
        else:
            raw = comps["raw_charges"]
            counts = X.graph_seg.count.astype(dtype)
            current = X.graph_seg.sum(raw)
            q = raw - mx.take((current - X.total_charge) / mx.maximum(counts, 1.0), X.batch, axis=0)
            domain = dict(
                charges=q, potential=mx.zeros_like(q), energy_local=zero_graph, energy_coulomb=zero_graph,
                residual=mx.abs(X.graph_seg.sum(q) - X.total_charge), stability_shift=zero_graph,
            )
        return domain

    def solve_spin():
        if flags.use_spin and spec.spin is not None:
            spin = _mlx_spin_forward(ctx, geo, comps, spins, features=features)
        else:
            spin = dict(
                energy=zero_graph, Jij=None, DMIij=None, pair_valid=None,
                Di=mx.zeros((X.n_atoms, 3, 3), dtype=dtype), magnetic_moments=mx.zeros_like(spins),
            )
        return spin

    domain, spin = spec.socket_plan.energy_feedback(solve_domain, solve_spin)
    domain_atom = mx.take(act_d, X.batch, axis=0)
    spin_atom = mx.take(act_s, X.batch, axis=0)
    domain["charges"] = domain["charges"] * domain_atom
    domain["potential"] = domain["potential"] * domain_atom
    for name in ("energy_local", "energy_coulomb", "residual", "stability_shift"):
        domain[name] = domain[name] * act_d
    spin["energy"] = spin["energy"] * act_s
    spin["Di"] = spin["Di"] * spin_atom[:, None, None]
    spin["magnetic_moments"] = spin["magnetic_moments"] * spin_atom[:, None]
    if spin.get("Jij") is not None:
        pair_activity = mx.take(act_s, spin["pair_graph"], axis=0)
        spin["Jij"] = spin["Jij"] * pair_activity
        spin["DMIij"] = spin["DMIij"] * pair_activity[:, None]
    return domain, spin


def _mlx_symmetrize_rank3(t: mx.array) -> mx.array:
    """Six-permutation average over the trailing (3, 3, 3) axes."""
    lead = t.ndim - 3
    axes = list(range(lead))
    total = t
    for order in ((0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        total = total + mx.transpose(t, axes + [lead + index for index in order])
    return total / 6.0


def _mlx_optical_terms(ctx: _MLXCtx, features: Dict[str, mx.array], geo: _MLXGeometry,
                       cells: mx.array,
                       grids: Optional[Dict[str, mx.array]], *, band=None, pos=None) -> Dict[str, mx.array]:
    """MLX mirror of ``UniversalOpticalKernel`` and the four optical sockets.

    Residues are formed from the same shared node and last-layer edge
    features as the Torch path; no separate backbone is evaluated. Every
    contraction uses the ``optical.*`` parameter names synced by the engine.
    """
    X, P, spec, dtype = ctx.X, ctx.P, ctx.spec, ctx.dtype
    B, N = X.n_graphs, X.n_atoms
    grids = grids or {}
    s, v, t2 = features["s"], features["v"], features["t2"]
    core_cutoff = _mlx_core_cutoff(geo, spec.ground)
    chart = X.extras.get("ipa_job",{}).get("packets")
    if "ipa_job" in X.extras and spec.ground.cutoff_c2 and geo.r.dtype == mx.float32:
        core_cutoff = _optical_quintic(geo.r, spec.ground.r_max, mx)
    shg_active = "nonlinear_shg" in spec.optical_sockets and "shg" in grids and not _complete_multiplet(chart)
    s, shg_contrast = _optical_contact(s, X.atomic_numbers, geo.r, core_cutoff, X.src, X.dst,
        X.edge_seg.sum, P.get("optical.contact"), mx,
        nonlinear=P.get("optical.shg_contact") if shg_active else None)
    pooled = X.graph_seg.mean(s)
    if "optical.attention_gate" in P:
        pooled = _optical_attention(s, pooled, _mlx_linear(P, "optical.attention_score", s),
                                    P["optical.attention_gate"], features.get("band_edge_projection", X.extras.get("band_edge_projection")),
                                    X.graph_seg.sum, X.graph_seg.expand, mx)
    inline=features.get("band_inline")
    offset=None
    if inline is not None:
        pooled=_inline_pool(s,pooled,inline,P["optical.inline_pop_gate"],X.graph_seg.sum,X.graph_seg.expand,mx)
        offset=_inline_offsets(inline,P["optical.jdos_to_poles.weight"],P["optical.bright_gate"],mx)
    prior_features = pooled + _mlx_silu(_mlx_linear(P, "optical.prior.trunk.0", pooled))
    def prior_read(name):
        return _mlx_linear(P, "optical.prior."+name, prior_features)
    contrast = prior_read("ipa_contrast") if "optical.prior.ipa_contrast.weight" in P else None
    exciton_logit = _mlx_linear(P, "optical.prior.exciton", prior_features)[:, 0]
    fraction = mx.maximum(_mlx_sigmoid(exciton_logit),
                          np.finfo(np.float32 if dtype == mx.float32 else np.float64).eps)
    fundamental, direct, logit, metal, qp, binding, exciton, native_edge, ipa = _electronic_references(
        prior_read("fundamental_gap_pos")[:, 0], prior_read("direct_gap")[:, 0],
        prior_read("metal")[:, 0], contrast, prior_read("qp_correction")[:, 0],
        prior_read("native_offset")[:, 0], fraction, spec.optics_gap_floor,
        spec.gap_temperature, spec.gap_threshold, mx, split_axis=spec.split_gap_axis,
        return_shifts="ipa_job" in X.extras,
        anchors=X.extras.get("ipa_job",{}).get("energy_axes"), exciton_logit=exciton_logit)
    if "ipa_job" in X.extras:
        ipa_shifts = ipa.pop("_optical_shifts")
    gap, ipa_metal = ipa["ipa_direct_gap_ev"], ipa["ipa_zero_gap_prob"]
    bse_edge = exciton if X.bse_native_axis is None else mx.where(X.bse_native_axis, native_edge, exciton)

    eye = mx.eye(3, dtype=dtype)
    basis2 = P["optical.rank2.st_basis"]
    basis3 = P["optical.rank3.st3_basis"]
    parallel, _, _, measure, dimensions = _mlx_periodic_geometry(ctx, cells, geo)

    # Rank-two Gram residues, positive semidefinite by construction.
    hidden = spec.hidden
    params = _mlx_mlp(P, "optical.rank2.node", s).reshape(N, spec.optics_poles, hidden + 2)
    amplitude = _mlx_exp(7.0 * mx.tanh(
        _mlx_mlp(P, "optical.rank2.amplitude", pooled)[:, 0] / 7.0))
    local_t2 = mx.einsum("nhk,kij->nhij", t2, basis2)
    perpendicular = eye[None]-mx.take(parallel,X.batch,axis=0)
    frame = None
    if spec.linear_normalize_multipoles or (shg_active and spec.shg_normalize_multipoles):
        frame = _optical_local_frame(v, t2, local_t2, mx)
    gram = _optical_gram(params, frame[1] if spec.linear_normalize_multipoles else local_t2,
                         eye, perpendicular, mx)
    gram = X.graph_seg.sum(gram.reshape(N, spec.optics_poles * 9))
    residues2 = gram.reshape(B, spec.optics_poles, 3, 3) * amplitude[:, None, None, None]
    if inline is not None:
        residues2=_inline_congruence(residues2,inline,P["optical.vel_gate"],mx)

    if shg_active:
        third, base = s, pooled
        if shg_contrast is not None:
            third = s+shg_contrast
            base = pooled+X.graph_seg.mean(shg_contrast)
        # Rank-three odd residues: symmetric and mixed-symmetry channels.
        edge_cutoff = core_cutoff
        u = geo.readout_axis(cubic=True)
        cubic = edge_cutoff[:, None, None, None] * (
            u[:, :, None, None] * u[:, None, :, None] * u[:, None, None, :])
        local3 = X.edge_seg.sum(cubic.reshape(int(u.shape[0]), 27)).reshape(N, 3, 3, 3)
        symmetric_local = _mlx_symmetrize_rank3(local3)
        coefficients = mx.einsum("nijk,hijk->nh", symmetric_local, basis3)
        reconstruction = mx.einsum("nh,hijk->nijk", coefficients, basis3)
        sym_hidden = site_hidden = _mlx_silu(_mlx_linear(P, "optical.rank3.sym.0", third))
        sym_hidden = sym_hidden - mx.take(X.graph_seg.mean(sym_hidden), X.batch, axis=0)
        gate = sym_hidden @ P["optical.rank3.sym.2.weight"].T
        channel0 = gate[..., None, None, None]*reconstruction[:, None]
        mixed = None
        if "optical.rank3.radial_multiplets" in P:
            radial, mixed = _shg_radial_multiplets(
                sym_hidden, u, edge_cutoff, basis3, P["optical.rank3.radial_multiplets"], X.edge_seg.sum, mx,
                site=(site_hidden, local3, P["optical.rank3.site_multiplets"]),
                mixed=P["optical.rank3.mixed_multiplets"])
            channel0 = channel0+radial
        if "optical.rank3.bond_response" in P:
            channel0 = channel0 + _shg_bond_response(
                X.atomic_numbers, X.src, X.dst, u, edge_cutoff, basis3,
                P["optical.rank3.bond_response"], X.edge_seg.sum, mx)
        channel0 = _mlx_symmetrize_rank3(channel0)
        weight1 = _mlx_mlp(P, "optical.rank3.mix", third).reshape(N, spec.optics_poles, hidden)
        vector, shg_t2 = v, local_t2
        if spec.shg_normalize_multipoles:
            vector, shg_t2 = frame
        raw1 = mx.einsum("nph,nhi,nhjk->npijk", weight1, vector, shg_t2)
        if mixed is not None:
            raw1 = raw1+mixed
        channel1 = raw1 - _mlx_symmetrize_rank3(raw1)
        stacked = mx.stack([channel0, channel1], axis=2)
        amplitude3 = _mlx_exp(8.0 * mx.tanh(
            _mlx_mlp(P, "optical.rank3.amplitude", base)[:, 0] / 8.0))
        stacked = X.graph_seg.sum(stacked.reshape(N, spec.optics_poles * 54))
        stacked = stacked.reshape(B, spec.optics_poles, 2, 3, 3, 3)
        if "optical.rank3.polar.weight" in P:
            stacked = stacked+_shg_polar_traces(sym_hidden, vector, local3, P["optical.rank3.polar.weight"],
                                               X.graph_seg.sum, B, mx)
        residues3 = stacked*amplitude3[:, None, None, None, None, None]

    def poles(threshold, df, bank="bank", q0=spec.optics_q0):
        prefix = "optical." + bank
        packed = _mlx_mlp(P, prefix + ".head", pooled).reshape(B, 2, spec.optics_poles)
        packed=_inline_ladder(packed,offset,mx)
        return _pole_parameters(packed,threshold,P[prefix+".log_steps"],df,q0,spec.optics_gamma_floor,mx)

    df_all = X.extras.get("optics_df", {})
    metal_gate = ipa_metal * _mlx_sigmoid(12. * (ipa_metal - spec.carrier_threshold))
    drude_raw = (_mlx_linear(P, "optical.prior.drude", prior_features)[:, 0]
                 if "optical.prior.drude.weight" in P else mx.zeros_like(metal))
    drude_weight = mx.where(mx.array(np.asarray(dimensions) > 0),
                            mx.array(X.counts_np, dtype=dtype) * metal_gate *
                            _mlx_softplus(drude_raw - 8.), 0.)
    centers, widths, dc = poles(gap, .01 if spec.optical_sum_budget else float(df_all.get("rpa", 0.01)))
    drude_scale = None
    if spec.optical_sum_budget:
        capacity = _electron_capacity(X.atomic_numbers, X.total_charge, pooled, X.graph_seg.sum, mx)
        interband_moment = _electronic_moment(centers, widths, dc, gap, ipa_metal, residues2, mx)
        moment = interband_moment
        if spec.optics_enable_drude:
            drude_scale = _mlx_exp(6.*mx.tanh(_mlx_mlp(P, "optical.drude_scale", pooled)[:,0]/6.))
            moment = moment+(drude_weight*drude_scale)[:,None,None]*parallel
        factor = _oscillator_factor(moment, capacity, mx)
        residues2 = residues2*factor[:,None,None,None]
        if spec.optics_enable_drude:
            drude_weight = drude_weight*factor
    alpha = mx.einsum("bp,bpij->bij", dc, residues2)
    D = vertices = None
    if spec.learn_ipa_response:
        D = _ipa_material_field(alpha, residues2, dc, mx.array(X.counts_np, dtype=dtype),
                                eye[None]-parallel, _mlx_mlp(P, "optical.ipa_reaction", pooled), mx)
        D = D * P["optical.ipa_reaction.enabled"]
        if "optical.ipa_profile.0.weight" in P:
            vertices = _ipa_modal_vertices(residues2,dc,_mlx_mlp(P,"optical.ipa_profile",pooled),mx)
        alpha = _ipa_modal_static(alpha,D,vertices,dc,mx)
    pack = _packet_linear(chart,residues2,mx)
    if pack is not None:
        alpha = _packet_select(pack,_ipa_screen_alpha(pack["alpha"],D,mx),alpha,mx)
    # The wire and sheet densities keep the complete 3x3 tensor: radial and
    # out-of-plane components must survive the dimension reduction.
    three = eye[None] + 4.0 * math.pi * alpha / measure[:, None, None]
    reduced = alpha / measure[:, None, None]
    is_three = mx.array(np.asarray(dimensions) == 3)[:, None, None]
    is_zero_static = mx.array(np.asarray(dimensions) == 0)[:, None, None]
    static_reduced = mx.where(is_three, three,
                              mx.where(is_zero_static, alpha, reduced))

    # Ionic head: alpha_ionic = sum_n L_n L_n^T with
    # L_n = a I + b P_perp + c T2 (Torch ``IonicPolarizabilityHead``). T2 is
    # the node-local traceless second moment of the bond unit vectors, built
    # from the geometry rather than from the 2e node channel.
    s = features["s"]  # Ionic response belongs to the original mechanical environment.
    ionic_scalars = _mlx_mlp(P, "optical.ionic.scalar", s)
    ionic_edge_s, _, _ = _mlx_ground_bonds(ctx,geo,features,core_cutoff)
    unit = geo.readout_axis()
    ionic_element = 0.25 * (unit[:, :, None] * unit[:, None, :]) - eye[None] / 12.0
    moment = _mlx_linear(P, "optical.ionic.moment", ionic_edge_s)[:, 0]
    ionic_edge_weight = core_cutoff * (4.*moment if spec.ionic_internal else _mlx_tanh(moment))
    ionic_moment = X.edge_seg.sum(ionic_edge_weight[:, None]
                                  * ionic_element.reshape(-1, 9))
    ionic_count = X.edge_seg.sum(core_cutoff[:, None]).squeeze(-1)
    ionic_aniso = (ionic_moment.reshape(N, 3, 3)
                   / _mlx_clamp(ionic_count, lo=1.0)[:, None, None])
    ionic_factor = (ionic_scalars[:, 0, None, None] * eye[None]
                    + ionic_scalars[:, 1, None, None] * perpendicular
                    + ionic_aniso)
    if spec.ionic_internal:
        rotation = None
        if any(d < 2 for d in dimensions):
            rotation = _ionic_rotation_projector(geo.pos, mx.array(dimensions), parallel,
                                                  X.graph_seg.mean, X.graph_seg.expand, mx)
        ionic_atomic = _ionic_internal_gram(ionic_factor, s, X.graph_seg.mean, X.graph_seg.expand, mx,
                                             rotation=rotation)
    else:
        ionic_atomic = ionic_factor @ mx.swapaxes(ionic_factor, -1, -2)
    alpha_ionic = (X.graph_seg.sum(ionic_atomic.reshape(N, 9)).reshape(B, 3, 3)
                   * _mlx_exp(P["optical.ionic.log_scale"]))
    # Reduced increment without the vacuum identity: 4 pi alpha / V in 3D.
    ionic_reduced = mx.where(is_three, 4.0 * math.pi * alpha_ionic / measure[:, None, None],
                             mx.where(is_zero_static, alpha_ionic,
                                      alpha_ionic / measure[:, None, None]))

    band_gap = mx.where(metal >= spec.gap_threshold, 0., fundamental)
    output = {
        "alpha_static": alpha,
        "static_polarizability_reduced": static_reduced,
        "ionic_polarizability_reduced": ionic_reduced,
        "relaxed_polarizability_reduced": static_reduced + ionic_reduced,
        "fundamental_gap_pos_ev": fundamental, "zero_gap_logit": logit, "zero_gap_prob": metal,
        "fundamental_gap_ev": band_gap, "band_gap": band_gap,
        "fundamental_gap_expected_ev": (1. - metal) * fundamental,
        "direct_gap_ev": direct, "qp_direct_gap_ev": qp, "qp_correction_ev": qp - direct,
        "bse_native_edge_ev": native_edge,
        "optical_onset_ev": gap, "exciton_edge_ev": exciton,
        "drude_weight": drude_weight,
        "gap_threshold_used": mx.full((B,), spec.gap_threshold, dtype=dtype), **ipa,
        "optical_prior_egap": gap,
        "optical_prior_metal": metal,
        "optical_prior_exciton": exciton,
        "optical_binding": binding,
    }
    # Inactive sockets still return the zero schema for every supplied grid,
    # matching the Torch path so a removed socket cannot change an output key.
    for _name, _key, _tail in (("ipa", "ipa_spectrum", (3, 3, 2)),
                               ("rpa", "rpa_spectrum", (3, 3, 2)),
                               ("bse", "bse_spectrum", (3, 3, 2)),
                               ("shg", "shg_spectrum", (3, 3, 3, 2))):
        if _name in grids:
            _length = int(grids[_name].reshape(-1).shape[0])
            output[_key] = mx.zeros((B, _length) + _tail, dtype=dtype)
    if "rpa_spectrum" in output:
        output["rpa_interband_spectrum"] = output["rpa_spectrum"]
    is_three_spectrum = mx.array(np.asarray(dimensions) == 3)[:, None, None, None]
    is_zero_spectrum = mx.array(np.asarray(dimensions) == 0)[:, None, None, None]

    def project_spectrum(spectrum):
        real, imaginary = spectrum[..., 0], spectrum[..., 1]
        reduced_real = real / measure[:, None, None, None]
        reduced_imag = imaginary / measure[:, None, None, None]
        dielectric_real = eye[None, None] + 4.0 * math.pi * real / measure[:, None, None, None]
        dielectric_imag = 4.0 * math.pi * imaginary / measure[:, None, None, None]
        return mx.stack((mx.where(is_three_spectrum, dielectric_real, mx.where(
                            is_zero_spectrum, real, reduced_real)),
                         mx.where(is_three_spectrum, dielectric_imag, mx.where(
                            is_zero_spectrum, imaginary, reduced_imag))), axis=-1)

    optical_drude = None
    linear_ladders = {"rpa":(centers,widths,dc)}
    paired = X.extras.get("paired_linear_grid", False)
    for name, socket, edge in (("rpa", "linear_optics_rpa", gap), ("ipa", "linear_optics_rpa", gap),
                               ("bse", "exciton_bse", bse_edge)):
        if name=="ipa" and paired:
            continue
        if socket not in spec.optical_sockets or name not in grids:
            continue
        grid = grids[name].reshape(-1)
        df = .01 if spec.optical_sum_budget else float(df_all.get(name, .01))
        residues = residues2
        if name == "ipa":
            centers, widths, dc = poles(edge, df)
            linear_ladders["ipa"] = centers,widths,dc
        if name == "bse":
            centers, widths, dc = poles(edge, df, "bse_bank", spec.optics_bse_q0)
            split = ~(is_three | is_zero_static)
            residues = _bse_residues(residues, _mlx_mlp(P, "optical.bse_gain", pooled),
                                     _mlx_mlp(P, "optical.bse_gain_perp", pooled), (eye[None] - parallel) * split, mx)
        real, imaginary = None, None
        moments = None
        if name == "bse" or pack is None or not pack["complete"]:
            if name == "bse":
                sensor = eta = None
                if X.bse_observation is not None:
                    sensor = _bse_resonant_grid(grid, X.bse_frames, qp, direct, gap, mx)
                    eta = mx.array(X.bse_observation, dtype=dtype)
                (real, imaginary), view, residues = _exciton_channel(
                    centers, widths, dc, grid, edge, binding, metal, residues,
                    capacity if spec.optical_sum_budget else None, mx, observation=eta, sensor=sensor)
            else:
                real, imaginary = _causal_interband_kernel(centers, widths, dc, grid, edge, ipa_metal, mx)
            if name == "bse" and X.bse_observation is not None:
                values = mx.einsum("bfpc,bpij->bfijc", mx.stack(view, axis=-1), residues)
                output["bse_observable_spectrum"] = project_spectrum(values)
            if name=="rpa" and vertices is not None:
                moments = mx.einsum("bfpc,bpuij->bfuijc",mx.stack((real,imaginary),axis=-1),vertices)
            real = mx.einsum("bfp,bpij->bfij", real, residues)
            imaginary = mx.einsum("bfp,bpij->bfij", imaginary, residues)
        if name!="bse" and pack is not None:
            r,i = _packet_rpa(pack,grid,mx)
            real = _packet_select(pack,r,real,mx)
            imaginary = _packet_select(pack,i,imaginary,mx)
        if name == "rpa":
            if D is not None:
                bare = mx.stack((real, imaginary), axis=-1)
                if paired:
                    output["ipa_spectrum"] = project_spectrum(bare)
                dressed = _ipa_material_screen(bare, D, mx, moments)
                real, imaginary = dressed[..., 0], dressed[..., 1]
            output["rpa_interband_spectrum"] = project_spectrum(mx.stack((real, imaginary), axis=-1))
        if name == "rpa" and spec.optics_enable_drude and any(dimensions):
            gamma = .05 + .25 * _mlx_softplus(_mlx_mlp(P, "optical.drude_gamma", pooled)[:, 0])
            if drude_scale is None:
                drude_scale = _mlx_exp(6. * mx.tanh(_mlx_mlp(P, "optical.drude_scale", pooled)[:, 0] / 6.))
            weight = output["drude_weight"] * drude_scale
            dr, di = _retarded_drude(grid, gamma, weight)
            optical_drude = gamma,weight,parallel
            real = real + dr[:, :, None, None] * parallel[:, None]
            imaginary = imaginary + di[:, :, None, None] * parallel[:, None]
        output[name + "_spectrum"] = project_spectrum(mx.stack((real, imaginary), axis=-1))
    if X.linear_observation is not None and ("linear_optics_rpa" in spec.optical_sockets or "static_em" in spec.optical_sockets):
        output.update(_linear_observation_views(
            X.linear_observation,output,grids if "linear_optics_rpa" in spec.optical_sockets else {},
            linear_ladders,gap,ipa_metal,residues2,D,vertices,optical_drude,project_spectrum,mx,
            paired=paired,explicit="ipa_job" in X.extras))
    if "nonlinear_shg" in spec.optical_sockets and "shg" in grids:
        selector = X.extras.get("shg_bse_axis")
        if selector is None:
            shg_edge, shg_metal = (gap, ipa_metal) if spec.shg_energy_reference == "ipa" else (exciton, metal)
        else:
            shg_edge = mx.where(selector, exciton, gap)
            shg_metal = mx.where(selector, metal, ipa_metal)
        shg_centers, shg_widths, shg_dc = poles(shg_edge, float(df_all.get("shg", 0.01)), "shg_bank", spec.optics_shg_q0)
        drive = _mlx_linear(P, "optical.shg_drive", pooled) if spec.permuted_shg else None
        def response(sensor=None):
            return _shg_pole_response(shg_centers,shg_widths,shg_dc,grids["shg"],shg_edge,shg_metal,residues3,
                                      P.get("optical.shg_collective"),drive,mx,sensor=sensor,mix=P.get("optical.shg_virtual_mix"))
        tensor = response() if pack is None or not pack["complete"] else None
        multiple = pack is not None and "multiplet" in pack
        if pack is not None and not multiple:
            compact = _packet_shg(pack,grids["shg"].reshape(-1),residues3,drive,mx)
            tensor = _packet_select(pack,compact,tensor,mx)
        scale = _mlx_exp(P["optical.log_nlo_scale"])
        raw = P.get("optical.nlo_gap_power_raw", mx.array(.5, dtype=dtype))
        gap_scale = _shg_gap_scale(shg_edge, raw, mx)
        ordinary = (scale * (gap_scale / measure)[:, None, None, None, None, None] * tensor
                    if tensor is not None else None)
        if multiple:
            value = (scale/measure)[:,None,None,None,None,None]*_multiplet_shg(
                pack,grids["shg"].reshape(-1),None if spec.ipa_mode=="pretrain" else drive,mx)
            ordinary = _packet_select(pack,value,ordinary,mx)
        output["shg_spectrum"] = ordinary
        if X.shg_observation is not None:
            output["shg_observable_spectrum"] = _shg_sensor_view(
                ordinary,X.shg_observation,lambda a: (scale*(gap_scale/measure)[:,None,None,None,None,None])*response(a),
                grids["shg"],mx,explicit=pack is not None or "ipa_job" in X.extras)
    if "ipa_job" in X.extras and (spec.optical_frozen_frame or (band is not None and "H_realspace" in band)):
        pbc = X.pbc_np & (np.linalg.norm(X.cells_np, axis=-1) > 1.e-8)
        width = (.05+.25*_mlx_softplus(_mlx_mlp(P, "optical.drude_gamma", pooled)[:, 0])
                 if spec.optics_enable_drude and "rpa" in grids else None)
        return _ipa_fuse(output, band, X.extras.get("band_layout", (None,None))[1], pos, cells, pbc, measure,
                         parallel, features["s"], {k: P["optical."+k] for k in _IPA_PARAMETERS},
                         grids, spec.optical_sockets, spec, dict(X.extras["ipa_job"], shifts=ipa_shifts,
                         student=pack,vjp=X.extras.get("optical_vjp",False),
                         inline_context=features.get("band_inline")), spec.orbital_shells,
                         spec.band_soc, width, 0., mx,
                         pooled, mx.array(X.counts_np, dtype=dtype), X.batch)
    if spec.optical_sum_budget and spec.static_em_closure_mode != "legacy":
        output["_closure_capacity"] = capacity
        output["_closure_interband"] = interband_moment*factor[:,None,None]
        output["_closure_carrier"] = (mx.zeros_like(interband_moment) if drude_scale is None else
                                      (drude_weight*drude_scale)[:,None,None]*parallel)
    return output


def _mlx_spectral_readouts(out, ctx, features, pos, cells, moments, geo):
    """Non-energetic responses of the same backbone state, in dependency order."""
    jobs = {}
    view=out
    def bands():
        nonlocal features,view
        out.update(_mlx_band_terms(ctx, features, pos, cells, moments))
        extra = ctx.X.extras
        if not ctx.spec.optical_sockets:
            return
        route=extra.get("band_route")
        active=bool(route is not None and route.active and extra.get("optical_vjp"))
        if route is not None:
            if route.isolate:
                features={k:mx.stop_gradient(t)if isinstance(t,mx.array)else t for k,t in features.items()}
            if active:
                h=out.pop("_project_h",out["H_realspace"])
                s=out.pop("_project_s",out["S_realspace"])
                h,s=_inline_mlx_band(h,s,extra["band_layout"][1],route)
                view=dict(out,H_realspace=h,S_realspace=s)
        view=_position_vertices(view,extra.get("electric_layout"),pos,cells,mx)
        if extra.get("population_mesh"):
            job = extra.get("ipa_job",{"tape":extra.get("inline_tape")})
            pop,extrema = _optical_population_probes(out,extra["band_layout"][1],ctx.X.pbc_np,
                                not (ctx.spec.band_soc and moments is not None),mx,job)
            job["extrema"] = extrema
            features = dict(features, band_edge_projection=pop)
        elif extra.get("population_source")=="path":
            features = dict(features, band_edge_projection=_band_path_population(out,mx,detach=True))
        panels=[] if active and extra.get("population_mesh") else None
        if "inline_tape" in extra or panels is not None:
            spec=ctx.spec
            pbc=ctx.X.pbc_np & (np.linalg.norm(ctx.X.cells_np,axis=-1)>1.e-8)
            context=_inline_from_band(view,extra["band_layout"][1],pos,cells,pbc,features["s"],
                spec.orbital_shells,spec.band_soc,
                ctx.P["optical.ipa_local"] if spec.optical_local_dipoles and "ipa_job" in extra else None,
                not (spec.band_soc and moments is not None),mx,cache=extra.get("inline_tape"),adjoint=active,
                panels=panels,trace_only="inline_tape" not in extra)
            features=dict(features,band_inline=context)
            if panels is not None:
                features["band_edge_projection"]=_inline_population_tangent(pop,panels,mx)
    def optics():
        if "ipa_job" in ctx.X.extras:
            ctx.X.extras["ipa_job"]["magnetic"] = moments is not None
        out.update(_mlx_optical_terms(ctx, features, geo, cells, ctx.X.extras.get("optics_grids"), band=view, pos=pos))
        _equilibrium_shg(out,ctx.X.extras.get("shg_projector"),mx)

        if "ionic_layout" in ctx.X.extras and ctx.spec.ionic_closure=="exact_delta":
            out["_ionic_gate"] = ctx.P["optical.ionic_delta_gate"]
        if ctx.spec.static_em_closure_mode != "legacy" or "ionic_layout" in ctx.X.extras:
            _, _, _, measure, dims = _mlx_periodic_geometry(ctx, cells, geo)
            out["_closure_measure"] = measure
            if ctx.spec.static_em_closure_mode == "coupled_delta":
                out["_closure_gate"] = ctx.P["optical.static_delta_gate"]
    if ctx.spec.optical_sockets:
        jobs["static_em"] = optics
    if ctx.spec.band_active and "band_layout" in ctx.X.extras:
        jobs["band_hamiltonian"] = bands
    ctx.spec.socket_plan.run(2,jobs,("pes_core",))
