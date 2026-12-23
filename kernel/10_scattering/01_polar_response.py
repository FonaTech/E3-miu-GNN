

def _mlx_epc_readout_guard(ctx):
    rows = ctx.X.extras.get("epc_layout")
    return bool(rows and rows[0].requested != ("phonon_freq_mev",) and ctx.dtype == mx.float32)


def _mlx_epc_wide(x):
    return x.astype(mx.float64) if isinstance(x, mx.array) and x.dtype == mx.float32 else x


def _mlx_epc_features(values):
    return {k: x.astype(mx.float32) if isinstance(x, mx.array) and x.dtype == mx.float64 else x
            for k, x in values.items()}


def _mlx_epc_context(ctx, prefix):
    p = {k: _mlx_epc_wide(x) for k, x in ctx.P.items() if k.startswith(prefix)}
    return replace(ctx, P=p, dtype=mx.float64, st_basis=_mlx_epc_wide(ctx.st_basis),
                   st3_basis=_mlx_epc_wide(ctx.st3_basis))


def _mlx_shared_features(ctx, spec, geo, condition, activity):
    """Guard the inputs to the orbital solver when an EPC eigenframe is requested.

    A rounded latent feature can exchange nearly crossing bands even with
    perfect Fourier accumulation. Use native MLX on the solver's CPU stream
    up to the shared readout. No second message-passing graph or Torch VJP.
    """
    if not _mlx_epc_readout_guard(ctx) and not (ctx.dtype==mx.float32 and ctx.X.extras.get("electric_layout") is not None):
        return _mlx_run_core(ctx, spec, geo, condition, activity)
    with MLXEngine._Scope(mx.cpu):
        wide = _mlx_epc_context(ctx, spec.prefix+".")
        high = _mlx_make_geometry(wide, _mlx_epc_wide(geo.pos), _mlx_epc_wide(geo.cells),
                                   _mlx_epc_wide(geo.shifts))
        return _mlx_epc_features(_mlx_run_core(wide, spec, high, _mlx_epc_wide(condition),
                                               _mlx_epc_wide(activity)))


def _band_packet_ranges(plan, width, channels, itemsize, *, work_bytes=256 << 20):
    """Budget scratch, not the number of atoms, paths or examples seen by the loss."""
    packets = []
    first = pending = 0
    for g, row in enumerate(plan):
        sites = row.nodes.stop-row.nodes.start
        # Live radial/angular factors and two realifications of the
        # complex blocks. The inner k tiler is independently bounded.
        count = (sites+len(row.edges))*(16*width**2 + 48*channels)
        if row.solve:
            count += 4*min(1 << 20, len(row.k)*(sites*width)**2)
        cost = itemsize*count
        if first < g and pending+cost > work_bytes:
            packets.append((first, g))
            first, pending = g, 0
        pending += cost
    if first < len(plan):
        packets.append((first, len(plan)))
    return packets


def _mlx_orbital_bases(ctx,prefix):
    """Mirror the readout's own tensor frame, including precision promotion.

    A float32 backbone promoted to double still contains its float32
    Gram-Schmidt frame. Band/EPC modules keep distinct nonpersistent
    constants. Substituting the backbone frame here perturbs H and S
    before the Bloch sum. The error also enters the implicit -E dS term.
    """
    def get(name,legacy):
        value=ctx.P.get(prefix+name,legacy)
        if value is None or value.dtype==ctx.dtype:
            return value
        return value.astype(ctx.dtype,stream=mx.cpu)
    return get("basis",ctx.st_basis),get("basis3",ctx.st3_basis)


def _mlx_band_terms(ctx, features, pos, cells, moments, *, work_bytes=256 << 20):
    """Partition independent Bloch jobs after a single backbone evaluation.

    This is inside the autograd bridge. Outputs are joined in the original
    order before any optical readout, normalization, loss or parameter update.
    """
    x = ctx.X
    extra = x.extras
    topology, plan = extra["band_layout"]
    if (not extra.get("band_spectral") or len(plan) < 2 or "band_trace_tape" not in extra
            or any(r.snapshot is not None for r in plan)
            or (extra.get("epc_layout") and extra["epc_layout"][0].requested != ("phonon_freq_mev",))):
        return _mlx_band_packet(ctx, features, pos, cells, moments)
    width = sum(2*l+1 for l in ctx.spec.orbital_shells)*(2 if ctx.spec.band_soc else 1)
    ranges = _band_packet_ranges(plan, width, features["s"].shape[-1], 8 if ctx.dtype == mx.float64 else 4,
                                 work_bytes=work_bytes)
    ptr = np.cumsum([0]+[len(r.edges) for r in plan])
    # A scrambled input topology is still a valid graph. Only use
    # zero-copy local slices for packets with contiguous edge indices.
    if (len(ranges) < 2 or any(len(r.edges) and (r.edges[0] != ptr[g] or r.edges[-1] != ptr[g+1]-1)
                               for g, r in enumerate(plan))):
        return _mlx_band_packet(ctx, features, pos, cells, moments)
    tape = extra["band_trace_tape"]
    limit = tape.setdefault("remaining", [1 << 30])
    parts, sizes = [], []
    for i, j in ranges:
        a, b = plan[i].nodes.start, plan[j-1].nodes.stop
        u, v = int(ptr[i]), int(ptr[j])
        rows = [replace(r, nodes=slice(r.nodes.start-a, r.nodes.stop-a), edges=r.edges-u)
                for r in plan[i:j]]
        src, dst, owner, offsets, rev, on = (z[u:v] for z in topology)
        edges = src-a, dst-a, owner-i, offsets, mx.where(rev < 0, rev, rev-u), on
        sub = tape.setdefault(("packet", i), {"remaining": limit})
        local = dict(extra, band_layout=(edges, rows), band_trace_tape=sub)
        z = None if x.atomic_numbers is None else x.atomic_numbers[a:b]
        call = replace(ctx, X=replace(x, atomic_numbers=z, extras=local))
        nodes = {name: value[a:b] if value is not None else None for name, value in features.items()
                 if name in ("s", "v", "a", "t2", "t3")}
        out = _mlx_band_packet(call, nodes, pos[a:b], cells[i:j], None if moments is None else moments[a:b])
        if not extra.get("band_trace_replay"):
            mx.eval(out)
        parts.append(out)
        sizes.append(b-a)
    result = {}
    for name in parts[0]:
        if name in ("H_realspace", "S_realspace","_project_h","_project_s"):
            onsite = [p[name][:n] for p, n in zip(parts, sizes)]
            hopping = [p[name][n:] for p, n in zip(parts, sizes)]
            result[name] = mx.concatenate(onsite+hopping)
        elif name == "eigenvalues_k":
            k, d = (max(p[name].shape[j] for p in parts) for j in (1, 2))
            result[name] = mx.concatenate([mx.pad(p[name], [(0, 0), (0, k-p[name].shape[1]),
                                                            (0, d-p[name].shape[2])]) for p in parts])
        elif name == "_epc_q_tf":
            result[name] = parts[0][name]
        else:
            result[name] = mx.concatenate([p[name] for p in parts])
    return result


def _mlx_band_packet(ctx, features, pos, cells, moments):
    spec = ctx.spec
    topology, plan = ctx.X.extras["band_layout"]
    precise = _mlx_epc_readout_guard(ctx)
    precise_blocks = precise or (ctx.dtype==mx.float32 and (
        "ipa_job" in ctx.X.extras or ctx.X.extras.get("electric_layout") is not None))
    if precise_blocks:
        with MLXEngine._Scope(mx.cpu):
            wide = _mlx_epc_context(ctx, ("edge_readout.", spec.ground.prefix+".rbf"))
            values = {k: _mlx_epc_wide(v) for k, v in features.items()}
            edge = _mlx_band_graph(wide, _mlx_epc_wide(pos), _mlx_epc_wide(cells),
                                   values, topology, spec.band_cutoff)
            # Use the same pre-rounding image vectors as _build_band_graph.
            # Odd centred moments can cancel between periodic neighbours.
            if "socket_modules.band_hamiltonian.multicentre" in ctx.P:
                moments_band=_multicentre_moments(edge["edge_vec"],ctx.X.atomic_numbers,
                    edge["edge_index"],min(spec.ground.r_max,spec.band_cutoff),mx).astype(ctx.dtype)
            edge = _mlx_epc_features(edge)
    else:
        edge = _mlx_band_graph(ctx, pos, cells, features, topology, spec.band_cutoff)
    prefix = "socket_modules.band_hamiltonian."
    p = {name[len(prefix):]: val for name, val in ctx.P.items() if name.startswith(prefix)}
    nodes = dict(features, site_z=ctx.X.atomic_numbers)
    basis,basis3=_mlx_orbital_bases(ctx,prefix)
    if plan and not precise_blocks and _mlx_uses_kernel(pos) and len(topology[0]):
        # Image bonds of the same atom collide in an atomic scatter.
        # Use the graph-local edge map, also in packets sliced by memory.
        source = np.empty(len(topology[0]), dtype=np.int32)
        for row in plan:
            source[row.edges] = row.source+row.nodes.start
        nodes["band_shell_reduce"] = _mlx_owned_rows(source, len(pos), pos.dtype)
    if "multicentre" in p:
        if precise_blocks:
            nodes["band_multipoles"]=moments_band
        else:
            nodes["band_multipoles"]=_multicentre_moments(
                edge["edge_vec"],ctx.X.atomic_numbers,edge["edge_index"],
                min(spec.ground.r_max,spec.band_cutoff),mx,reduction=nodes.get("band_shell_reduce"))
    if plan and plan[0].snapshot is not None and plan[0].snapshot.get("capture_readout"):
        plan[0].snapshot["coefficients"] = nodes, edge, basis, basis3, moments
    paired = None
    if (spec.band_orthogonal and not spec.band_soc and "epc_layout" in ctx.X.extras
            and ctx.X.extras["epc_layout"][0].requested != ("phonon_freq_mev",)):
        paired = {n: ctx.P["socket_modules.epc_socket."+n] for n in _EPC_PAIR_PARAMETERS}
    blocks = _band_real_blocks(p, nodes, edge, basis, basis3, spec.orbital_shells,
                               spec.band_soc, spec.band_orthogonal, moments, mx, radius=spec.band_cutoff,
                               epc_precision=precise_blocks, paired=paired)
    extra = ctx.X.extras
    out = _band_observables(blocks[:4], plan, mx, replay=extra.get("band_replay"),
                            epc_precision=precise, spectral=extra.get("band_spectral", False),
                            frame_inference=extra.get("band_frame_inference", False),
                            levels_only=extra.get("band_score_only", False),
                            validation_spectrum=extra.get("band_validation_spectrum"),
                            trace_tape=extra.get("band_trace_tape"), trace_replay=extra.get("band_trace_replay", False))
    route=extra.get("band_route")
    if (spec.optical_sockets and extra.get("optical_vjp") and route is not None
            and route.isolate and route.active):
        # Same adjoint as _BandGradGate. Only this inexpensive orbital
        # readout is replayed and only for an actual optical reverse pass.
        def fixed(source):
            return {k:mx.stop_gradient(t)if isinstance(t,mx.array)else t for k,t in source.items()}
        frozen=None if moments is None else mx.stop_gradient(moments)
        readout=_band_real_blocks(p,fixed(nodes),fixed(edge),basis,basis3,spec.orbital_shells,
                  spec.band_soc,spec.band_orthogonal,frozen,mx,radius=spec.band_cutoff,epc_precision=precise_blocks)
        out["_project_h"],out["_project_s"]=_inline_plain_blocks(readout,plan,mx)
    if "epc_layout" in ctx.X.extras:
        prefix = "socket_modules.epc_socket."
        p = {name[len(prefix):]: val for name, val in ctx.P.items() if name.startswith(prefix)}
        basis,basis3=_mlx_orbital_bases(ctx,prefix)
        out.update(_epc_short_blocks(p, nodes, edge, basis, basis3, spec.orbital_shells,
                                     spec.band_soc, spec.band_orthogonal, ctx.X.extras["epc_layout"], mx,
                                     orbital=out, radius=spec.band_cutoff, paired=blocks[4:] or None,
                                     linear_work=spec.linear_work))
    return out


_BAND_OUTPUTS = ("H_realspace", "S_realspace", "H_k", "S_k", "eigenvalues_k", "eigenvectors_k",
                 "band_gap_ev", "band_direct_gap_ev", "vbm_ev", "cbm_ev", "band_zero_gap_logit",
                 "band_teacher_mask", "band_edge_projection")


# sqrt(hbar^2/(amu angstrom^2 eV)). D is in eV/(amu angstrom^2).
_PHONON_EV = 1.054571817e-34 / math.sqrt(1.66053906660e-27 * 1.e-20 * 1.602176634e-19)
_EPC_OUTPUTS = ("g_long_bloch", "g_mnnu_sq", "phonon_freq_mev", "electron_linewidth",
                "eliashberg_lambda", "eliashberg_weights", "deformation_potential", "born_neutral",
                "epc_gamma_loss")
_EPC_SHORT = ("g_short_realspace", "dS_short_realspace")
# Auxiliary outputs exist only on the corresponding supervised views. Keep
# the MLX forward packing, VJP and Torch view on one list.
_EPC_AUX = ("epc_purity", "epc_force_purity", "epc_vertex_sq", "phonon_dynamical_short", "phonon_eigenvalues_mev2",
            "phonon_short_mean_mev2", "phonon_short_spread_mev2", "phonon_internal_work")
_EPC_FACTORS = ("_epc_hop_h", "_epc_hop_s", "_epc_field", "_epc_q_tf", "_epc_stretch", "_epc_unit",
                "_epc_connection", "_epc_partition", "_epc_link", "_epc_stiffness")


def _epc_mode(value):
    mode = str(value or "head").strip().lower()
    if mode not in ("head", "exact", "hybrid"):
        raise ValueError("epc_ad_mode must be head, hybrid or exact")
    return mode


def _epc_neutral_born(born, xp):
    return born - _bsum(born, 0, xp)[None] / born.shape[0]


def _epc_physical_born(row, derivative, xp):
    """Project Born charges in e onto the acoustic sum rule.

    The model differentiates with respect to the input coordinate f,
    where the physical field is field_scale * f. External tensors already
    use the physical field convention.
    """
    if row.born_input is not None:
        z = _barray(row.born_input, derivative, xp)
    else:
        scale = float(getattr(row, "field_scale", 1.))
        if not math.isfinite(scale) or scale <= 0.:
            if row.dimension and not row.short_only:
                raise ValueError("Polar EPC requires a positive field_scale or epc_born_input in e")
            return xp.zeros_like(derivative)
        z = derivative / scale
    return _epc_neutral_born(z, xp)


def _epc_reciprocal(cell, axes):
    """Fractional reciprocal coordinates -> inverse angstrom, without vacuum images."""
    active = np.asarray(cell, float)[axes]
    basis = np.zeros((3, 3))
    if len(active):
        basis[axes] = 2.*np.pi*np.linalg.solve(active@active.T, active)
    return basis


def _epc_wave_grid(cell, axes, ewald):
    """One reciprocal stencil for all q points of a structure."""
    reciprocal = _epc_reciprocal(cell, axes)
    limit2 = -4.*ewald*math.log(1.e-10)
    # |G_i| <= |a_i| |Q| / 2pi + 1/2, including skew lattices.
    extent = np.ceil(np.linalg.norm(cell, axis=1)*math.sqrt(limit2)/(2.*np.pi)+.5).astype(int)*axes
    integers = np.array(list(itertools.product(*(range(-m, m+1) for m in extent))))
    translations = integers @ reciprocal
    # The comoving length belongs to the real-space range separation.
    # A supercell folds the same physical carriers into a smaller zone.
    radius = math.sqrt(ewald)
    return translations, reciprocal, limit2, radius


def _epc_waves(cell, axes, q, ewald, *, grid=None):
    """Finite range separation, with the same Cartesian cutoff for every cell."""
    if not np.any(axes):
        return np.zeros((1, 3))
    translations, reciprocal, limit2, _ = grid or _epc_wave_grid(cell, axes, ewald)
    waves = translations + (q-np.rint(q)) @ reciprocal
    norm2 = np.sum(waves**2, axis=-1)
    return waves[(norm2 > 0.) & (norm2 < limit2)]


def _epc_k0(x):
    """K0 on a fixed, non-differentiated reciprocal mesh (geometry metadata)."""
    return torch.special.modified_bessel_k0(torch.as_tensor(x, dtype=torch.float64)).numpy()


def _epc_carriers(dimension, metal, q_tf, radius, xp, *, threshold=None, dn_dmu=None):
    """Additive free-carrier term in the inverse reduced Coulomb kernel.

    dn/dmu is per length, area or volume in eV^-1 Å^-d. When supplied it
    replaces the TF prior, so a doped semiconductor can carry charge even
    with a finite band gap. The prior for a wire uses the volume DOS of an
    equivalent cylinder with cross section pi*radius^2.
    """
    if dn_dmu is not None:
        return COULOMB_EV_ANGSTROM*dn_dmu*(4.*math.pi if dimension == 3 else
                                           2.*math.pi if dimension == 2 else 1.)
    # A finite-logit classifier never produces p == 0. Interpreting its
    # uncertainty as mobile charge erases the directional insulating limit
    # for every nonzero p, however small. Switch from zero to the metal
    # prior with two continuous derivatives over [threshold/2, threshold].
    # Explicit carrier fractions retain their original continuous meaning.
    fraction = metal
    if threshold is not None and threshold > 0.:
        u = xp.clip((threshold-metal)*(2./threshold), 0., 1.)
        fraction = metal*_c2_cutoff_unit(u)
    tf2 = fraction*q_tf*q_tf
    if dimension == 3:
        return tf2
    if dimension == 2:
        return tf2/(xp.sqrt(tf2+1.e-30)+1.e-15)
    return .25*radius*radius*tf2


def _epc_coulomb(qcart, dimension, measure, alpha, metal, xp, *, ewald=.12, radius=1., gate=True, q_tf=1.,
                 range_tensor=None, carriers=None):
    """Screened dipole interaction. 'alpha' is epsilon-infinity in 3D.

    qcart uses inverse angstrom. The Thomas-Fermi coefficient is 1/A^2.
    At exactly Gamma the macroscopic G=0 potential is set to zero. A
    directional limit is obtained by supplying a small nonzero wave vector.
    """
    qcart = np.asarray(qcart, float).reshape(-1, 3)
    norm2 = np.sum(qcart*qcart, axis=-1)
    valid = norm2 > 0.
    s = np.where(valid, norm2, 1.)
    q2, q = _barray(s, alpha, xp), _barray(qcart, alpha, xp)
    if dimension == 0:
        return xp.zeros_like(q2)
    if dimension not in (1, 2, 3) or measure <= 0 or radius <= 0 or ewald <= 0:
        raise ValueError("Invalid periodic measure, wire radius or Ewald parameter")
    qa = _bsum((q@alpha)*q, -1, xp)
    # Compressibility enters once, additively in the inverse interaction.
    # Finite-q fields survive in a conductor with finite screening length.
    if not gate:
        carriers = 0.
    elif carriers is None:
        carriers = _epc_carriers(dimension, metal, q_tf, radius, xp)
    if dimension == 3:
        kernel = 4.*math.pi / (qa + carriers + 1.e-30)
    elif dimension == 2:
        kernel = 2.*math.pi / (xp.sqrt(q2) + 2.*math.pi*qa + carriers)
    else:
        k0 = _barray(_epc_k0(np.sqrt(s)*radius), alpha, xp)
        kernel = 2.*k0 / (1. + 2.*k0*(qa + carriers))
    attenuation = s/(4.*ewald) if range_tensor is None else np.sum(qcart*(qcart@range_tensor), axis=1)
    prefactor = COULOMB_EV_ANGSTROM * np.exp(-attenuation) * valid / float(measure)
    return kernel * _barray(prefactor, alpha, xp)


def _epc_carrier_fit(source, phase, active, scaled, gamma, xp):
    """Weighted least squares for overlapping Bloch carriers.

    X_K = sqrt(w_K/N) exp(i K.tau). The fit solves one Hermitian positive
    system for the whole reciprocal stencil. At Gamma, the uniform carrier
    has unit weight, so A e_0 = X† X_0 and the projected source kills X_0.
    """
    weights = _c2_cutoff_unit(scaled)
    carriers = phase[_bindex(active, phase, xp)]
    if gamma:
        carriers = _bcat((carriers, _bpair(xp.ones_like(phase[:1, :, 0]), xp)), 0, xp)
        weights = np.append(weights, 1.)
    rows, sites = source.shape[:2]
    carriers = carriers*_barray(np.sqrt(weights/sites), phase, xp)[:, None, None]
    x = _bblock(xp.swapaxes(carriers, 0, 1), xp)
    gram = _bt(x, xp) @ x + _barray(np.diag(np.tile(1.-weights, 2)), x, xp)
    dual = (torch.cholesky_solve(_bt(x, xp), torch.linalg.cholesky(gram)) if xp is torch
            else _mlx_spd_columns(gram, _bt(x, xp)))
    a = xp.swapaxes(source, 1, 2).reshape(rows*3, sites, 2)
    overlap = _bcomplex(_bblock(a, xp) @ x, xp)
    # A carrier K acts on shorter wavelengths, never on its own row.
    # Use a smooth order on [0, radius). Beyond the window, every
    # source receives the full projection. This protects the leading
    # long-wave dipole and the same-wave quadrupole in a large cell.
    order = np.ones((rows, len(weights)))
    odds = scaled/(1.-scaled)
    ratio = odds[None, :]/odds[:, None]
    order[active, :len(active)] = _c2_cutoff_unit(np.minimum(1., ratio))
    driving = overlap.reshape(rows, 3, len(weights), 2)*_barray(order, source, xp)[:, None, :, None]
    shift = _bcomplex(_bblock(driving.reshape(rows*3, len(weights), 2), xp) @ dual, xp)
    shift = shift.reshape(rows, 3, sites, 2)
    return source - xp.swapaxes(shift, 1, 2)


def _epc_comoving_sources(source, waves, phase, radius, gamma, xp):
    """Suppress rigid motion in microscopic sources in every folded sector.

    A repeated cell folds several wave vectors into one zone. Their
    carriers are orthogonal by the finite lattice sum, so the Gram matrix
    splits into sectors and the projection in each one stays unchanged.
    """
    if not radius:
        return source
    norm = np.linalg.norm(waves, axis=1)
    active = np.flatnonzero((norm > 0.) & (norm < radius))
    count = len(active) + int(gamma)
    if not count:
        return source
    if count == 1:
        if gamma:
            return source - _bsum(source, 1, xp)[:, None] / source.shape[1]
        if len(waves) == 1:
            return source
        center = int(active[0])
        carrier = phase[center][None, :, None, :]
        dual = carrier*_barray(np.array([1., -1.]), source, xp)
        common = _bsum(_bmul(source, carrier, xp), 1, xp)[:, None]/source.shape[1]
        weights = _c2_cutoff_unit(float(norm[center])/radius)*(np.arange(len(waves)) != center)
        return source - _barray(weights, source, xp)[:, None, None, None]*_bmul(common, dual, xp)

    # Distinct carriers can be nearly parallel when a large cell contains
    # a compact cluster. Accumulate and factor the Gram matrix in double
    # precision. MPS lacks cholesky_solve. Both transfers preserve the tape.
    scaled = norm[active]/radius
    if xp is torch:
        device = "cpu" if source.device.type == "mps" else source.device
        work = source.to(device).double()
        phases = phase.to(device).double()
        result = _epc_carrier_fit(work, phases, active, scaled, gamma, xp)
        return result.to(source.dtype).to(source.device)
    with MLXEngine._Scope(mx.cpu):
        value = _epc_carrier_fit(source.astype(mx.float64), phase.astype(mx.float64),
                                 active, scaled, gamma, xp)
        return value.astype(source.dtype)



def _validate_epc_quadrupole(value, n):
    """Effective Q[atom, displacement, charge, charge] in e Å, cell gauge."""
    a = _mlx_numpy_of(value)
    if (a.shape != (n, 3, 3, 3) or not np.isrealobj(a) or not np.isfinite(a).all() or
            not np.allclose(a, a.swapaxes(-1, -2), rtol=1.e-6, atol=1.e-9)):
        raise ValueError("Expected real finite Q[atom, displacement, i, j] in e Å, symmetric in i,j")
    return .5*(a+a.swapaxes(-1, -2))


def _epc_sheet_axis(cell, axes, cfg):
    """Oriented sheet normal. Reversing it reverses both odd form factors."""
    if np.count_nonzero(axes) != 2 or not getattr(cfg, "epc_sheet_dipoles", True):
        return None
    vector = np.cross(*np.asarray(cell, float)[axes])
    length = np.linalg.norm(vector)
    if length <= 1.e-10:
        raise ValueError("Two independent lattice vectors are required for a sheet")
    return vector / length


def _epc_odd_sheet(waves, q, positions, born, phase, quad, row, xp):
    """Leading transverse sheet term in the mixed electrical boundary convention.

    A vertical dipolar source is i |Q| Z_perp in the charge convention
    used by _epc_long_range. Its test potential is |Q| z at the orbital
    site. The negative odd kernel gives the downward linear nonanalytic
    contribution to the dynamical matrix. Keeping the first power of |Q|
    in the vertex and the force constants sets epsilon_perp(0) = 1.
    """
    axis = _barray(row.sheet_normal, born, xp)
    norm = np.linalg.norm(waves, axis=1)
    lengths = _barray(norm, born, xp)
    z = positions @ axis
    z = z - _bsum(z, 0, xp) / positions.shape[0]
    height = (lengths[:, None] * z[None, :])[..., None]
    normal = xp.einsum("a,nab->nb", axis, born)
    # i exp(-i theta) = sin(theta) + i cos(theta).
    real = phase[..., 1, None] * normal
    imag = phase[..., 0, None] * normal
    if quad is not None:
        mixed = xp.einsum("a,gb,njab->gnj", axis, q, quad)
        real = real + phase[..., 0, None] * mixed
        imag = imag - phase[..., 1, None] * mixed
    source = _bstack((real, imag), -1, xp) * lengths[:, None, None, None]
    metric = getattr(row, "range_tensor", None)
    power = norm**2/(4.*row.ewald) if metric is None else np.sum(waves*(waves@metric), -1)
    coefficient = np.divide(np.exp(-power), norm, out=np.zeros_like(norm), where=norm > 0.)
    potential = _barray(coefficient, born, xp) * (-2.*math.pi*COULOMB_EV_ANGSTROM/float(row.measure))
    return height, source, potential


def _epc_polar_fields(waves, positions, born, alpha, metal, row, xp, *, quadrupole=None, gamma=False, q_tf=1.,
                       split_vertex=False, carriers=None):
    """Return dipole sources and potentials in the cell-periodic Bloch gauge.

    Source phases include the basis positions. The diagonal potential
    e^{iQ.r_i} is symmetrized with S(k) later, so a constant potential
    corresponds to a rigid shift of a generalized eigenproblem.
    """
    n = born.shape[0]
    if not len(waves) or not row.dimension:
        return (None, None) if split_vertex else None
    if carriers is None and row.metal_gate:
        carriers = _epc_carriers(row.dimension, metal, q_tf, row.radius, xp,
                                 threshold=getattr(row, "carrier_threshold", None),
                                 dn_dmu=getattr(row, "dn_dmu", None))
    v = _epc_coulomb(waves, row.dimension, row.measure, alpha, metal, xp, ewald=row.ewald,
                     radius=row.radius, gate=row.metal_gate, q_tf=q_tf, carriers=carriers,
                     range_tensor=getattr(row, "range_tensor", None))
    q = _barray(waves, born, xp)
    theta = q @ positions.T
    if xp is torch:
        cos, sin = torch.cos(theta), torch.sin(theta)
    else:
        # The FP64 host tangent has a distinct scalar tail. Keep every
        # physical phase in a vector lane independent of the q tile size.
        # Even a last-bit change can rotate a nearly acoustic doublet.
        size = theta.size
        pad = (-size) % 32 if _mlx_is_f64(theta) else 0
        if pad:
            padded = mx.concatenate((theta.reshape(-1), mx.zeros((pad,), dtype=theta.dtype)))
            cos = _mlx_cos64(padded)[:size].reshape(theta.shape)
            sin = _mlx_sin64(padded)[:size].reshape(theta.shape)
        else:
            cos, sin = _mlx_cos(theta), _mlx_sin(theta)
    phase = _bstack((cos, sin), -1, xp)
    charge = xp.einsum("ga,nab->gnb", q, born)
    if quadrupole is None:
        quadrupole = getattr(row, "quadrupole", None)
    real, imag = charge*cos[..., None], -charge*sin[..., None]
    transverse = row.dimension == 2 and getattr(row, "sheet_normal", None) is not None
    quad = None
    if quadrupole is not None:
        # Electron potential +i (q.Z - i q.Q.q/2) exp(-i q.tau).
        # Use the SAME complex source for the non-analytic force constants,
        # retaining dipole-quadrupole interference and the Q-Q term.
        quad = _barray(quadrupole, born, xp)
        second = .5*((q[:, :, None]*q[:, None, :]).reshape(-1, 9) @ quad.reshape(n*3, 9).T)
        second = second.reshape(-1, n, 3)
        if transverse:
            axis = _barray(row.sheet_normal, born, xp)
            zz = xp.einsum("a,b,njab->nj", axis, axis, quad)
            second = second - .5 * _bsum(q*q, -1, xp)[:, None, None] * zz
        real = real - second*sin[..., None]
        imag = imag - second*cos[..., None]
    source = _bstack((real, imag), -1, xp)
    phases, sources, potentials = [phase], [source], [v]
    if transverse:
        height, odd, potential = _epc_odd_sheet(waves, q, positions, born, phase, quad, row, xp)
        phases.append(phase * height)
        sources.append(odd)
        potentials.append(potential)
    # Project each charge source using the *unit* Bloch carrier. The
    # odd test function includes a height and is not a unit phase.
    moving = [_epc_comoving_sources(x, waves, phase, getattr(row, "asr_radius", None), gamma, xp)
              for x in sources]
    joined = lambda a: a[0] if len(a) == 1 else _bcat(a, 0, xp)
    potential = joined(potentials)
    fields = joined(phases), joined(moving).reshape(-1, 3*n, 2), potential
    if not split_vertex:
        return fields
    origin = getattr(row, "phase_origin", None)
    if origin is None:
        return fields, fields
    # A prescribed site origin changes only the electronic test function.
    # Only the in-plane Bloch factor is common. The mirror-odd potential
    # still samples the signed height of each orbital above the midplane.
    carrier = xp.broadcast_to(phase[:, origin:origin+1], phase.shape)
    common = joined([carrier, carrier * height]) if transverse else carrier
    vertex = common, fields[1], potential
    return fields, vertex


def _epc_nonanalytic(fields, masses, xp):
    """Hermitian dipolar term with a mass-weighted acoustic null space at Gamma."""
    _, source, potential = fields
    x = source/_barray(np.repeat(np.sqrt(masses), 3), source, xp)[None, :, None]
    return _bcomplex(_bt(_bblock(x, xp), xp) @ _bblock(x*potential[..., None, None], xp), xp)


def _epc_long_range(fields, displacements, s_in, s_out, xp, *, orthogonal=False, orbitals=None):
    """Return the factorized Bloch kernel and its mode contraction.

    The public kernel [site, ion, Cartesian, Re/Im] is in eV/angstrom
    BEFORE arbitrary phonon eigenvector phases. For orbital indices i,j its
    complete matrix element is (V_i S_ij(k) + S_ij(k+q) V_j)/2.
    """
    count, n, _, _ = displacements.shape
    d = s_in.shape[1]
    if fields is None:
        zero = s_in*0.
        lr = zero[:, None]+_barray(np.zeros((1, count, 1, 1, 1)), zero, xp)
        return _barray(np.zeros((n, n, 3, 2)), zero, xp), lr
    phase, source, potential = fields
    electric = _bcomplex(_bblock(xp.swapaxes(phase, 0, 1), xp)
                         @ _bblock(source*potential[:, None, None], xp), xp)
    kernel = _bstack((-electric[..., 1], electric[..., 0]), -1, xp)
    delta = xp.swapaxes(displacements.reshape(count, 3*n, 2), 0, 1)
    value = _bcomplex(_bblock(kernel, xp) @ _bblock(delta, xp), xp)
    owners = np.repeat(np.arange(n),d//n) if orbitals is None else orbitals.atoms
    if len(owners)!=d:
        raise ValueError("EPC potential needs the owner of every active spin-orbital")
    diagonal = xp.swapaxes(value, 0, 1)[:, _bindex(owners, value, xp)]
    if orthogonal:
        # S = I is purely real. Its real part multiplies BOTH real
        # and imaginary amplitudes. Pairwise multiplication by [1, 0]
        # would erase the imaginary part and short/long interference.
        lr = diagonal[None, :, :, None]*s_in[:, None, :, :, :1]
        return kernel.reshape(n, n, 3, 2), lr
    lr = .5*(_bmul(diagonal[None, :, :, None], s_in[:, None], xp)
             + _bmul(s_out[:, None], diagonal[None, :, None], xp))
    return kernel.reshape(n, n, 3, 2), lr


def _epc_averager(energies, xp, eta=1.e-4):
    """Project onto contiguous degenerate subspaces, treating membership as fixed."""
    delta = xp.abs(energies[..., 1:]-energies[..., :-1])
    if xp is torch:
        labels = (delta >= eta).long().cumsum(dim=-1)
    else:
        labels = mx.cumsum((delta >= eta).astype(mx.int32), axis=-1)
    labels = _bcat((xp.zeros_like(energies[..., :1]), labels), -1, xp)
    mask = labels[..., :, None] == labels[..., None, :]
    w = mask.to(energies) if xp is torch else mask.astype(energies.dtype)
    return w/_bsum(w, -1, xp)[..., None]


def _epc_mm(x, y, xp):
    """Complex contraction with a single real block on the left."""
    n = x.shape[-3]
    z = _bblock(x, xp) @ _bcat((y[..., 0], y[..., 1]), -2, xp)
    return _bstack((z[..., :n, :], z[..., n:, :]), -1, xp)


def _epc_amplitudes(vertex, overlap, e, c, f, d, xp):
    def project(value):
        return _epc_mm(_epc_mm(_bdagger(d, xp)[:, None], value, xp), c[:, None], xp)
    pulay = .5*(f[:, None, :, None, None]+e[:, None, None, :, None])
    w = project(overlap)
    return project(vertex)-pulay*w, w


def _epc_purities(amplitude, xp):
    """Normalized fourth-order interference invariants of a complex EPC vertex.

    For each of the three matricizations G (phonon, final, initial), use
    tr[(G G†)^2] / tr[G G†]^2. This retains coherent paths that |g|² loses
    without fixing arbitrary phases or choosing vectors in a multiplet.
    Always form the smaller Gram matrix. The leading axis is a k tile.
    """
    denom = _bsum(amplitude*amplitude, (1, 2, 3, 4), xp)
    # An amplitude far below 1 micro-eV has no useful phase information.
    u = amplitude/xp.sqrt(denom+1.e-16)[:, None, None, None, None]
    values = []
    for axis in (1, 2, 3):
        a = xp.swapaxes(u, 1, axis).reshape(u.shape[0], u.shape[axis], -1, 2)
        if a.shape[1] > a.shape[2]:
            a = _bdagger(a, xp)
        gram = _epc_mm(a, _bdagger(a, xp), xp)
        values.append(_bsum(gram*gram, (1, 2, 3), xp))
    return _bstack(values, 1, xp)


def _epc_phase_reference(values, mask):
    """g [k,q,final,initial,mode,2] in eV. Keep no phase targets in model inputs."""
    if values.ndim != 6 or values.shape[-1] != 2:
        raise ValueError("g_mnnu requires complex amplitudes or a trailing Re,Im pair")
    valid = mask.all(axis=-1)
    data = np.where(valid[..., None], values, 0.).astype(np.float64, copy=False)
    signal = np.sum(data*data, axis=-1)
    # A missing entry cannot be interpreted as a coherent selection-rule zero.
    use = valid.all(axis=(2, 3, 4)) & (signal.sum(axis=(2, 3, 4)) > 1.e-12)
    result = np.zeros(use.shape+(3,), dtype=np.float64)
    ki, qi = np.nonzero(use)
    chunk = max(1, (1 << 18)//math.prod(data.shape[2:]))
    for start in range(0, len(ki), chunk):
        idx = (ki[start:start+chunk], qi[start:start+chunk])
        part = torch.from_numpy(data[idx]).movedim(3, 1)
        result[idx] = _epc_purities(part, torch).numpy()
    return signal, valid, (result, use)


def _epc_phase_moments(vertex, overlap, e, c, f, v, zpf2, selection, xp):
    """Fractional band-window projectors are invariant even at a crossing."""
    amplitude, _ = _epc_amplitudes(vertex, overlap, e, c, f, v, xp)
    return _epc_phase_contraction(amplitude, e, f, zpf2, selection, xp)


def _epc_phase_contraction(amplitude, e, f, zpf2, selection, xp):
    def factor(energies, ids):
        selected = np.zeros(energies.shape[-1])
        selected[ids] = 1.
        weight = _epc_averager(energies, xp) @ _barray(selected[:, None], energies, xp)
        return xp.sqrt(weight[..., 0])
    if selection[0] is not None:
        amplitude = amplitude*factor(e, selection[0])[:, None, None, :, None]
    if selection[1] is not None:
        amplitude = amplitude*factor(f, selection[1])[:, None, :, None, None]
    keep = zpf2 > 0.
    zpf = xp.where(keep, xp.sqrt(xp.where(keep, zpf2, xp.ones_like(zpf2))), xp.zeros_like(zpf2))
    return _epc_purities(amplitude*zpf.reshape(-1, zpf.shape[-1], 1, 1, 1), xp)


def _epc_rotation_offset(w, axis, xp):
    """Project zero onto the interval of weights of one band frame.

    A common weight changes only the metric adjoint. Use zero whenever
    there is a masked band or a sign change. Subtracting the first band
    everywhere instead creates spurious rotations entirely within an
    unobserved, often nearly degenerate subspace in finite precision.
    """
    lo, hi = _bmin(w, axis, xp), _bmax(w, axis, xp)
    z = xp.zeros_like(lo)
    base = xp.maximum(lo, z)+xp.minimum(hi, z)
    return base[:, :, None] if axis == 2 else base[:, :, :, None]


def _epc_intensity_adjoint(e, c, f, d, si, so, m, w, cotangent, xp):
    """Differentiate |D^H V C - (f+e) D^H U C/2|^2 in a moving metric.

    For C^H S C = I, dC=C K and K+K^H=-C^H dS C. A weight common
    to every initial band contributes a Hermitian M^H weight M. Its
    rotation derivative is identically zero. Send that term to S directly
    before the inverse eigenvalue gap can amplify FP32 cancellation noise.
    The final-state frame obeys the same identity. No band is detached.
    """
    def mm(x, y):
        return _epc_mm(x, y, xp)
    def adj(x):
        return _bdagger(x, xp)
    weights = 2.*cotangent[..., None]
    bar = weights*m
    pulay = .5*(f[:, None, :, None, None]+e[:, None, None, :, None])
    def physical(t):
        return mm(mm(d[:, None], t), adj(c)[:, None])
    gv, gu = physical(bar), physical(-pulay*bar)
    dp = -.5*_bsum(w*bar, (1, 4), xp)
    ge, gf = _bsum(dp, 1, xp), _bsum(dp, 2, xp)
    def frame(x, u, s, final):
        # Pullbacks of the two frames share one formula after transposition.
        a, b = (adj(m), adj(w)) if final else (m, w)
        g = xp.swapaxes(weights, 2, 3) if final else weights
        common = _epc_rotation_offset(g, 3, xp)
        ah = adj(a)
        herm = _bsum(mm(ah, common*a), 1, xp)
        rotation = _bsum(mm(ah, (g-common)*a), 1, xp)
        metric = _bsum(mm(adj(b), adj(bar) if final else bar), 1, xp)
        delta = x[:, :, None]-x[:, None, :]
        # The commutator with the energy diagonal comes from the Pulay term.
        local = rotation+.5*delta[..., None]*metric
        return mm(mm(s, u), local), -.5*mm(mm(u, herm), adj(u))
    gc, gsi = frame(e, c, si, False)
    gd, gso = frame(f, d, so, True)
    return gv, gu, ge, gc, gf, gd, gsi, gso
