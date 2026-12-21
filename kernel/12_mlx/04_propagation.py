

# --------------------------------------------------------------------------
# MLX engine: forward state.
# --------------------------------------------------------------------------
@dataclass
class _MLXCtx:
    P: Dict[str, mx.array]
    X: _MLXGraphInputs
    spec: _MLXModelSpec
    dtype: Any
    st_basis: mx.array
    st3_basis: Optional[mx.array]
    aug_provider: Optional[Callable[[str, int, int], Dict[str, mx.array]]] = None
    aug_cursor: Dict[str, int] = field(default_factory=dict)
    d4_bridge: Any = None
    allow_host_sync: bool = True
    stats: Dict[str, Any] = field(default_factory=dict)
    qeq_geometry: Optional[Tuple[mx.array, mx.array, mx.array]] = None


def _mlx_axis_ratio(v, length):
    """Avoid underflow of intermediate powers of length in a nested VJP."""
    d = length[:, None]
    if d.dtype == mx.float32:
        # Exactly scale both operands by a common binary exponent. With
        # d >= 1e-12 the tiny-edge branch keeps 6.71e-5 <= d' < 6711.
        # The rational map and all of its spatial derivatives are unchanged.
        f = mx.where(d < 1.e-4, 67108864., 1.)
        return (v * f) / (d * f)
    return v / d


@dataclass
class _MLXGeometry:
    pos: mx.array
    cells: mx.array
    shifts: mx.array
    edge_vec: mx.array
    r: mx.array
    u: mx.array
    bu: mx.array   # (E, 5, 3)  sum_d B[k,c,d] u_d
    uu: mx.array   # (E, 5)
    cutoff: Dict[Tuple[float, bool], mx.array]
    l3: Optional[Dict[str, mx.array]] = None
    orbital: bool = False
    lattice: Optional[tuple] = None
    radial: Optional[tuple] = None
    bonds: Optional[tuple] = None

    def readout_axis(self, *, cubic=False):
        """Match the state readouts, without modifying the core direction.

        The message-passing blocks alone use r + eps. A second epsilon in
        a harmonic changes its length and its radial derivative (three
        powers for the polar response and four for elastic anisotropy).
        """
        if self.orbital and not cubic:
            return self.u
        length = _mlx_clamp(self.r, lo=1.e-9) if cubic else self.r
        return _mlx_axis_ratio(self.edge_vec, length)


def _mlx_make_geometry(ctx: _MLXCtx, pos: mx.array, cells: mx.array, shifts: mx.array, *,
                       orbital: bool = False) -> _MLXGeometry:
    X = ctx.X
    edge_vec = _mlx_owned_take(X, pos, "dst") + shifts - _mlx_owned_take(X, pos, "src")
    # Clamp *before* sqrt so the VJP never sees 0/0 on an onsite edge.
    r = mx.sqrt(_mlx_clamp(mx.sum(edge_vec * edge_vec, axis=-1), lo=1.e-24))
    # The core uses an additive epsilon. The hopping readout instead
    # normalizes by the already clamped length. A second epsilon here
    # perturbs narrow transition integrals and the mixed response VJP.
    u = _mlx_axis_ratio(edge_vec, r if orbital else r + 1.e-12)
    basis = ctx.P.get("edge_readout.st_basis", ctx.st_basis) if orbital else ctx.st_basis
    bu = mx.einsum("kcd,ed->ekc", basis, u)
    uu = mx.sum(bu * u[:, None, :], axis=-1)
    geo = _MLXGeometry(pos=pos, cells=cells, shifts=shifts, edge_vec=edge_vec, r=r, u=u,
                       bu=bu, uu=uu, cutoff=dict(), orbital=orbital)
    if ctx.st3_basis is not None and (ctx.spec.ground.use_l3 or ctx.spec.response.use_l3):
        b3 = ctx.st3_basis
        b3u = mx.einsum("mabc,ec->emab", b3, u)        # (E,7,3,3)
        b3uu = mx.einsum("emab,eb->ema", b3u, u)       # (E,7,3)
        uuu = mx.sum(b3uu * u[:, None, :], axis=-1)    # (E,7)
        c_mk = mx.einsum("emab,kab->emk", b3u, basis)         # (E,7,5)
        geo.l3 = dict(b3uu=b3uu, uuu=uuu, c_mk=c_mk)
    return geo


def _mlx_core_cutoff(geo: _MLXGeometry, spec: _MLXCoreSpec) -> mx.array:
    key = float(spec.r_max), spec.cutoff_c2
    cached = geo.cutoff.get(key)
    if cached is None:
        x = geo.r / max(1e-12, spec.r_max)
        if spec.cutoff_c2:
            cached = _c2_cutoff_unit(mx.clip(x, 0., 1.))
        else:
            out = 0.5 * (_mlx_cos(math.pi * x) + 1.0)
            cached = out * (x < 1.0).astype(out.dtype)
        geo.cutoff[key] = cached
    return cached


def _mlx_radial_basis(P, prefix: str, kind: str, r: mx.array, r_max: float) -> mx.array:
    if kind == "gaussian":
        diff = r[:, None] - P[prefix + ".centers"][None, :]
        return _mlx_exp(-P[prefix + ".gamma"] * diff * diff)
    if kind == "trainable":
        raw = P[prefix + ".centers"]
        centers = _gaussian_centers(raw, float(r_max), raw.shape[0])
        gamma = _mlx_clamp(_mlx_softplus(P[prefix + "._gamma_unconstrained"]), lo=1e-12)
        diff = r[:, None] - centers[None, :]
        return _mlx_exp(-gamma[None, :] * diff * diff)
    rr = _mlx_clamp(r, lo=1e-12)
    x = rr[:, None] * P[prefix + ".freq"][None, :]
    return P[prefix + ".norm"] * _mlx_sin(x) / rr[:, None]


# --------------------------------------------------------------------------
# MLX engine: blocks.
# --------------------------------------------------------------------------
def _mlx_gate(x: mx.array) -> mx.array:
    return _mlx_smooth_scalar_bound(x)[..., None]


def _mlx_block_so3(ctx: _MLXCtx, prefix: str, s, v, t, geo: _MLXGeometry, rbf, cutoff, average):
    P, X = ctx.P, ctx.X
    src_dst = X.dst
    s_j = _mlx_owned_take(X, s, "dst")
    v_j = _mlx_owned_take(X, v, "dst")
    t_j = _mlx_owned_take(X, t, "dst")
    transfer = X.extras.get("bloch_transfer")
    if transfer is not None:
        s_j, v_j, t_j = (_bloch_neighbour(x, transfer) for x in (s_j, v_j, t_j))
    w = _mlx_mlp(P, prefix + ".filter", rbf) * cutoff[:, None]
    w_ss, w_sd, w_sq, w_vv, w_vs, w_vc, w_vt, w_tt, w_tu, w_tv = mx.split(w, 10, axis=-1)
    u = geo.u
    u_b = u[:, None, :]
    dot_vu = mx.sum(v_j * u_b, axis=-1)
    quad_t = mx.sum(t_j * geo.uu[:, None, :], axis=-1)
    msg_s = w_ss * s_j + w_sd * dot_vu + w_sq * quad_t
    cross_vu = _mlx_xcross(v_j, u_b)
    t_u = t_j @ geo.bu
    msg_v = w_vv[..., None] * v_j + (w_vs * s_j)[..., None] * u_b + w_vc[..., None] * cross_vu + w_vt[..., None] * t_u
    vu_l2 = v_j @ mx.swapaxes(geo.bu, 1, 2)
    msg_t = w_tt[..., None] * t_j + (w_tu * s_j)[..., None] * geo.uu[:, None, :] + w_tv[..., None] * vu_l2
    agg_s = average(msg_s)
    agg_v = average(msg_v)
    agg_t = average(msg_t)
    x = mx.concatenate([s, agg_s, mx.sum(v * v, axis=-1), mx.sum(t * t, axis=-1)], axis=-1)
    ds, gate_v, gate_t, gate_self = mx.split(_mlx_mlp(P, prefix + ".update", x), 4, axis=-1)
    s_new = _mlx_layer_norm(P, prefix + ".norm", s + ds)
    self_vec = _mlx_xcross(_mlx_channel_linear(P, prefix + ".self_v_a", v), _mlx_channel_linear(P, prefix + ".self_v_b", v))
    v_new = _mlx_smooth_equivariant_bound(v + _mlx_gate(gate_v) * agg_v + _mlx_gate(gate_self) * self_vec)
    t_new = _mlx_smooth_equivariant_bound(t + _mlx_gate(gate_t) * agg_t)
    t_norm = mx.sqrt(mx.sum(t_new * t_new, axis=-1) + 1e-12)
    t_gate = _mlx_smooth_scalar_bound(_mlx_silu(_mlx_linear(P, prefix + ".t_act_s", s_new) + _mlx_linear(P, prefix + ".t_act_norm", t_norm)))
    t_new = _mlx_smooth_equivariant_bound(t_new * t_gate[..., None])
    return s_new, v_new, t_new


def _mlx_block_o3(ctx: _MLXCtx, prefix: str, use_l3: bool, s, v, a, t2, t3, geo: _MLXGeometry, rbf, cutoff, average):
    P, X = ctx.P, ctx.X
    dst = X.dst
    s_j = _mlx_owned_take(X, s, "dst")
    v_j = _mlx_owned_take(X, v, "dst")
    a_j = _mlx_owned_take(X, a, "dst")
    t2_j = _mlx_owned_take(X, t2, "dst")
    transfer = X.extras.get("bloch_transfer")
    if transfer is not None:
        s_j, v_j, a_j, t2_j = (_bloch_neighbour(x, transfer) for x in (s_j, v_j, a_j, t2_j))
    n_chunks = 18 if use_l3 else 12
    w = _mlx_mlp(P, prefix + ".filter", rbf) * cutoff[:, None]
    chunks = mx.split(w, n_chunks, axis=-1)
    w_ss, w_sd, w_sq2 = chunks[0], chunks[1], chunks[2]
    off = 3
    w_sq3 = None
    if use_l3:
        w_sq3 = chunks[3]
        off = 4
    w_vv, w_vs, w_vt, w_va = chunks[off], chunks[off + 1], chunks[off + 2], chunks[off + 3]
    off2 = off + 4
    w_v3 = None
    if use_l3:
        w_v3 = chunks[off2]
        off2 += 1
    w_aa, w_av = chunks[off2], chunks[off2 + 1]
    off3 = off2 + 2
    w_t2t, w_t2u, w_t2v = chunks[off3], chunks[off3 + 1], chunks[off3 + 2]
    off4 = off3 + 3
    w_t2_3u = w_t3t = w_t3u3 = w_t3t2u = None
    if use_l3:
        w_t2_3u = chunks[off4]
        off4 += 1
        w_t3t, w_t3u3, w_t3t2u = chunks[off4], chunks[off4 + 1], chunks[off4 + 2]

    u = geo.u
    u_b = u[:, None, :]
    dot_vu = mx.sum(v_j * u_b, axis=-1)
    quad_t2 = mx.sum(t2_j * geo.uu[:, None, :], axis=-1)
    msg_s = w_ss * s_j + w_sd * dot_vu + w_sq2 * quad_t2
    t3_j = None
    if use_l3:
        t3_j = _mlx_owned_take(X, t3, "dst")
        if transfer is not None:
            t3_j = _bloch_neighbour(t3_j, transfer)
        quad_t3 = mx.sum(t3_j * geo.l3["uuu"][:, None, :], axis=-1)
        msg_s = msg_s + w_sq3 * quad_t3

    t2_u = t2_j @ geo.bu
    cross_au = _mlx_xcross(a_j, u_b)
    msg_v = (
        w_vv[..., None] * v_j
        + (w_vs * s_j)[..., None] * u_b
        + w_vt[..., None] * t2_u
        + w_va[..., None] * cross_au
    )
    if use_l3:
        msg_v = msg_v + w_v3[..., None] * (t3_j @ geo.l3["b3uu"])

    cross_vu = _mlx_xcross(v_j, u_b)
    msg_a = w_aa[..., None] * a_j + w_av[..., None] * cross_vu

    vu_l2 = v_j @ mx.swapaxes(geo.bu, 1, 2)
    msg_t2 = (
        w_t2t[..., None] * t2_j
        + (w_t2u * s_j)[..., None] * geo.uu[:, None, :]
        + w_t2v[..., None] * vu_l2
    )
    msg_t3 = None
    if use_l3:
        msg_t2 = msg_t2 + w_t2_3u[..., None] * (t3_j @ geo.l3["c_mk"])
        t2u_l3 = t2_j @ mx.swapaxes(geo.l3["c_mk"], 1, 2)
        msg_t3 = (
            w_t3t[..., None] * t3_j
            + (w_t3u3 * s_j)[..., None] * geo.l3["uuu"][:, None, :]
            + w_t3t2u[..., None] * t2u_l3
        )

    agg_s = average(msg_s)
    agg_v = average(msg_v)
    agg_a = average(msg_a)
    agg_t2 = average(msg_t2)
    agg_t3 = average(msg_t3) if use_l3 else None
    return _mlx_o3_update_sites(P, prefix, use_l3, s, v, a, t2, t3, agg_s, agg_v, agg_a, agg_t2, agg_t3)


def _mlx_o3_update_sites(P, prefix, use_l3, s, v, a, t2, t3, agg_s, agg_v, agg_a, agg_t2, agg_t3):
    v2 = mx.sum(v * v, axis=-1)
    a2 = mx.sum(a * a, axis=-1)
    t2n = mx.sum(t2 * t2, axis=-1)
    if use_l3:
        t3n = mx.sum(t3 * t3, axis=-1)
        x = mx.concatenate([s, agg_s, v2, a2, t2n, t3n], axis=-1)
        ds, gate_v, gate_a, gate_t2, gate_self_a, gate_t3 = mx.split(_mlx_mlp(P, prefix + ".update", x), 6, axis=-1)
    else:
        x = mx.concatenate([s, agg_s, v2, a2, t2n], axis=-1)
        ds, gate_v, gate_a, gate_t2, gate_self_a = mx.split(_mlx_mlp(P, prefix + ".update", x), 5, axis=-1)

    s_new = _mlx_layer_norm(P, prefix + ".norm", s + ds)
    self_ax = _mlx_xcross(_mlx_channel_linear(P, prefix + ".self_v_a", v), _mlx_channel_linear(P, prefix + ".self_v_b", v))
    v_new = _mlx_smooth_equivariant_bound(v + _mlx_gate(gate_v) * agg_v)
    a_new = _mlx_smooth_equivariant_bound(a + _mlx_gate(gate_a) * agg_a + _mlx_gate(gate_self_a) * self_ax)
    t2_new = _mlx_smooth_equivariant_bound(t2 + _mlx_gate(gate_t2) * agg_t2)
    t2_norm = mx.sqrt(mx.sum(t2_new * t2_new, axis=-1) + 1e-12)
    t2_gate = _mlx_smooth_scalar_bound(_mlx_silu(_mlx_linear(P, prefix + ".t2_act_s", s_new) + _mlx_linear(P, prefix + ".t2_act_norm", t2_norm)))
    t2_new = _mlx_smooth_equivariant_bound(t2_new * t2_gate[..., None])
    t3_new = None
    if use_l3:
        t3_new = _mlx_smooth_equivariant_bound(t3 + _mlx_gate(gate_t3) * agg_t3)
        t3_norm = mx.sqrt(mx.sum(t3_new * t3_new, axis=-1) + 1e-12)
        t3_gate = _mlx_smooth_scalar_bound(_mlx_silu(_mlx_linear(P, prefix + ".t3_act_s", s_new) + _mlx_linear(P, prefix + ".t3_act_norm", t3_norm)))
        t3_new = _mlx_smooth_equivariant_bound(t3_new * t3_gate[..., None])
    return s_new, v_new, a_new, t2_new, t3_new


# --------------------------------------------------------------------------
# MLX engine: cores.
# --------------------------------------------------------------------------
def _mlx_element_encoder(ctx: _MLXCtx, prefix: str, spec: Dict[str, Any], z: mx.array) -> mx.array:
    P = ctx.P
    max_z = int(spec["max_z"])
    idx = mx.clip(z, 1, max_z) - 1
    table = P[prefix + ".prop_matrix"]
    phys = mx.take(table, idx, axis=0)
    if ctx.aug_provider is not None and spec["aug_prob"] > 0.0:
        draw = ctx.aug_provider(prefix, int(phys.shape[0]), max_z)
        if draw is not None:
            mask = draw["mask"]
            if spec["aug_mix_max"] > 0.0:
                phys2 = mx.take(table, draw["idx2"], axis=0)
                lam = draw["lam"]
                keep = draw["one_minus_lam"] if "one_minus_lam" in draw else 1.0 - lam
                phys = mx.where(mask, keep * phys + lam * phys2, phys)
            if spec["aug_noise_std"] > 0.0:
                phys = mx.where(mask, phys + draw["noise"], phys)
    hidden = _mlx_mlp(P, prefix + ".encoder", phys.astype(table.dtype))
    return _mlx_layer_norm(P, prefix + ".encoder.3", hidden)


def _mlx_core_embedding(ctx: _MLXCtx, spec: _MLXCoreSpec) -> mx.array:
    P, X = ctx.P, ctx.X
    if spec.element_encoder is not None:
        if X.atomic_numbers is not None:
            z = X.atomic_numbers
        else:
            zs = P[spec.prefix + ".type_zs"]
            if X.atom_types is not None:
                idx = mx.clip(X.atom_types, 0, int(zs.shape[0]) - 1)
            else:
                idx = mx.clip(mx.argmax(X.node_attrs, axis=-1).astype(mx.int32), 0, int(zs.shape[0]) - 1)
            z = mx.take(zs, idx, axis=0).astype(mx.int32)
        return _mlx_element_encoder(ctx, spec.prefix + ".element_encoder", spec.element_encoder, z)
    weight = P[spec.prefix + ".embed.weight"]
    if X.atom_types is not None:
        owner = getattr(X, "extras", {}).get("species_owner")
        if owner is not None and weight.dtype == mx.float32:
            # Several atoms may read the same trainable row. Reduce the
            # transpose in atom order, without a dense one-hot matrix.
            n = int(weight.shape[1])
            key = "species_reduce_" + str(n)
            if key not in X.extras:
                X.extras[key] = _mlx_ordered_take(X.atom_types, owner, n)
            if X.extras[key] is not None:
                return X.extras[key](weight.T)
        return mx.take(weight.T, X.atom_types, axis=0)
    if X.node_attrs is not None:
        return X.node_attrs.astype(weight.dtype) @ weight.T
    raise ValueError("The core requires atom_types, node_attrs, or atomic_numbers")


def _mlx_core_rbf(ctx, geo, spec):
    # One entry per live deformation. The phantom and live iterations have
    # different parameter dictionaries even if all values agree numerically.
    cached = geo.radial
    if cached is None or cached[0] is not ctx.P or cached[1] is not spec:
        value = _mlx_radial_basis(ctx.P, spec.prefix+".rbf", spec.rbf_kind if spec.o3 else "gaussian",
                                  geo.r, spec.r_max)
        geo.radial = cached = (ctx.P,spec,value)
    return cached[2]


def _mlx_ground_bonds(ctx, geo, features, cutoff):
    # The hopping graph has its own radii and never shares this entry. An
    # isolated optical feature or compensated cutoff also starts a new entry.
    signature = (ctx.P, features["s"], features["v"], cutoff)
    cached = geo.bonds
    if cached is None or any(x is not y for x,y in zip(signature,cached[0])):
        rbf = _mlx_core_rbf(ctx,geo,ctx.spec.ground)
        edge_s,edge_v = _mlx_edge_readout(ctx,geo,features,rbf,cutoff)
        geo.bonds = cached = (signature, (edge_s,edge_v,rbf))
    return cached[1]


def _mlx_run_core(ctx: _MLXCtx, spec: _MLXCoreSpec, geo: _MLXGeometry, film_condition=None, film_activity=None):
    P = ctx.P
    n = ctx.X.n_atoms
    H = spec.hidden
    dtype = ctx.dtype
    rbf = _mlx_core_rbf(ctx,geo,spec)
    cutoff = _mlx_core_cutoff(geo, spec)
    edges = ctx.X.edge_seg
    average = edges.mean
    if spec.smooth_neighbors:
        mass = mx.sqrt(1.0 + mx.square(edges.sum(cutoff)))
        def average(values):
            return edges.sum(values) / mass.reshape((-1,) + (1,) * (values.ndim - 1))
    s = _mlx_core_embedding(ctx, spec)
    v = mx.zeros((n, H, 3), dtype=dtype)
    if not spec.o3:
        t = mx.zeros((n, H, 5), dtype=dtype)
        for layer in range(spec.num_layers):
            s, v, t = _mlx_block_so3(ctx, f"{spec.prefix}.layers.{layer}", s, v, t, geo, rbf, cutoff, average)
        return dict(s=s, v=v, a=None, t2=t, t3=None)
    a = mx.zeros((n, H, 3), dtype=dtype)
    t2 = mx.zeros((n, H, 5), dtype=dtype)
    t3 = mx.zeros((n, H, 7), dtype=dtype) if spec.use_l3 else None
    for layer in range(spec.num_layers):
        if spec.enable_film and film_condition is not None:
            film_values = _mlx_linear(P, f"{spec.prefix}.film_layers.{layer}", film_condition)
            if film_activity is not None:
                film_values = film_values * film_activity
            gamma_s, beta_s, gamma_tensor = mx.split(film_values, 3, axis=-1)
            gamma_s = 0.25 * mx.tanh(gamma_s)
            beta_s = _mlx_smooth_scalar_bound(beta_s, max_abs=5.0)
            gamma_tensor = 0.25 * mx.tanh(gamma_tensor)
            s = s * (1.0 + gamma_s) + beta_s
            gate = (1.0 + gamma_tensor)[..., None]
            v = v * gate
            a = a * gate
            t2 = t2 * gate
            if t3 is not None:
                t3 = t3 * gate
        s, v, a, t2, t3 = _mlx_block_o3(ctx, f"{spec.prefix}.layers.{layer}", spec.use_l3, s, v, a, t2, t3, geo, rbf, cutoff, average)
    return dict(s=s, v=v, a=a, t2=t2, t3=t3)


# --------------------------------------------------------------------------
# MLX engine: ground/response.
# --------------------------------------------------------------------------
def _mlx_l1_read_energy(ctx, scalar, offsets, *, refs=None, conditioning=None):
    X = ctx.X
    atoms = _mlx_mlp(ctx.P, "ground.energy_head", scalar if conditioning is None else scalar + conditioning)
    if X.extras.get("omit_elemental_offsets", False):
        contributions = atoms[:, 0] if refs is None else mx.take_along_axis(atoms, refs[:, None], axis=1)[:, 0]
    elif refs is None:
        contributions = atoms[:, 0] + mx.take(offsets, X.atom_types, axis=0)
        reference_delta = X.extras.get("energy_reference_delta")
        if reference_delta is not None:
            contributions = contributions + reference_delta
    else:
        contributions = mx.take_along_axis(atoms, refs[:, None], axis=1)[:, 0] + offsets[refs, X.atom_types]
    return X.graph_seg.sum(contributions), contributions


def _mlx_l1_state(ctx, geo, *, reference_slots=None, charge=None,
                  film_condition=None, film_activity=None, features=None):
    spec, P, X = ctx.spec.ground, ctx.P, ctx.X
    if features is None:
        features = _mlx_run_core(ctx, spec, geo, film_condition, film_activity)
    refs = X.graph_seg.expand(reference_slots) if reference_slots is not None else None
    conditioning = X.graph_seg.expand(_mlx_linear(P, "ground.charge_head", charge)) if charge is not None else None
    offsets = P["ground.atomic_energies"] if refs is None else P["ground.atomic_offsets"]
    energy, atomic = _mlx_l1_read_energy(ctx, features["s"], offsets, refs=refs, conditioning=conditioning)
    layout = X.extras.get("moment_layout")
    if layout is not None:
        atomic = atomic + _moment_energy(geo.pos, geo.cells, X.atom_types,
                                         P["ground.moment_coefficients"], layout, mx)
        energy = X.graph_seg.sum(atomic)
    return energy, atomic, features


def _mlx_ground_forward(ctx: _MLXCtx, geo: _MLXGeometry, film_condition=None,
                        film_activity=None, features=None):
    charge = None
    if "ground.charge_head.weight" in ctx.P:
        counts = mx.maximum(ctx.X.graph_seg.count.astype(ctx.dtype), 1.0)
        per_atom = ctx.X.total_charge.astype(ctx.dtype) / counts
        charge = mx.stack([per_atom, mx.ones_like(per_atom)], axis=-1)
    energy, atomic, _ = _mlx_l1_state(
        ctx, geo, charge=charge, film_condition=film_condition,
        film_activity=film_activity, features=features,
    )
    return energy, atomic


def _mlx_adapt_features(ctx: _MLXCtx, features: Dict[str, mx.array]) -> Dict[str, mx.array]:
    """MLX mirror of the zero-initialized EquivariantAdapter."""
    P = ctx.P
    z = _mlx_silu(_mlx_linear(P, "response.adapter.down", features["s"]))
    s = features["s"] + _mlx_linear(P, "response.adapter.up_scalar", z)
    gain_v = mx.tanh(_mlx_linear(P, "response.adapter.up_polar", z))[:, :, None]
    gain_a = mx.tanh(_mlx_linear(P, "response.adapter.up_axial", z))[:, :, None]
    gain_t = mx.tanh(_mlx_linear(P, "response.adapter.up_tensor", z))[:, :, None]
    a = features.get("a")
    return {"s": s, "v": features["v"] * (1.0 + gain_v),
            "a": None if a is None else a * (1.0 + gain_a),
            "t2": features["t2"] * (1.0 + gain_t),
            "t3": None if features.get("t3") is None else features["t3"] * (1.0 + gain_t)}


def _mlx_response_components(ctx: _MLXCtx, geo: _MLXGeometry, film_condition=None,
                             film_activity=None, features=None):
    P, X = ctx.P, ctx.X
    spec = ctx.spec
    if features is None:
        features = _mlx_run_core(ctx, spec.ground, geo, film_condition, film_activity)
    feats = _mlx_adapt_features(ctx, features)
    s, v, t = feats["s"], feats["v"], feats["t2"]
    q = _mlx_mlp(P, "response.q_head", s)[:, 0]
    w_mu = mx.tanh(_mlx_mlp(P, "response.mu_gate", s))
    atomic_dipoles = mx.sum(w_mu[..., None] * v, axis=1)
    alpha_raw = _mlx_mlp(P, "response.alpha_iso_head", s)[:, 0]
    alpha_iso = _mlx_softplus(alpha_raw)
    w_a = _mlx_mlp(P, "response.alpha_aniso_gate", s)
    alpha_l2 = mx.sum(w_a[..., None] * t, axis=1)
    basis = P.get("response.st_basis", ctx.st_basis)
    alpha_aniso = (alpha_l2 @ basis.reshape(5, 9)).reshape(-1, 3, 3)
    eye = mx.eye(3, dtype=ctx.dtype)
    atomic_alpha = _bounded_atomic_alpha(alpha_iso, alpha_aniso, eye, mx)
    alpha = X.graph_seg.sum(atomic_alpha)
    hardness = _mlx_softplus(_mlx_mlp(P, "response.hardness_head", s)[:, 0]) + spec.qeq_hardness_min
    axial = feats["a"] if feats["a"] is not None else mx.zeros_like(v)
    return dict(
        raw_charges=q,
        atomic_dipoles=atomic_dipoles,
        atomic_polarizability=atomic_alpha,
        polarizability=alpha,
        chi=_mlx_mlp(P, "response.chi_head", s)[:, 0],
        hardness=hardness,
        c6_scale=_mlx_softplus(_mlx_mlp(P, "response.c6_scale_head", s)[:, 0] + _SOFTPLUS_UNIT_SHIFT),
        scalar_features=s,
        polar_features=v,
        tensor_features=t,
        axial_features=axial,
    )


def _mlx_wavefunction_forward(ctx: _MLXCtx, scalar_features: mx.array) -> mx.array:
    P, X = ctx.P, ctx.X
    pooled = X.graph_seg.mean(scalar_features)
    packed = _mlx_mlp(P, "wavefunction_head.readout", pooled)
    basis = P["wavefunction_head.symmetric_basis"].astype(packed.dtype)
    k = int(basis.shape[-1])
    return (packed @ basis.reshape(int(basis.shape[0]), k * k)).reshape(-1, k, k)


def _mlx_cell_fill(ctx: _MLXCtx) -> mx.array:
    """Cached ``_orthogonal_cell_fill`` of the batch, for safe 3x3 inversion."""
    X = ctx.X
    cached = X.extras.get("cell_fill")
    if cached is None:
        cached = mx.array(_orthogonal_cell_fill(X.cells_np, X.pbc_np), dtype=ctx.dtype)
        X.extras["cell_fill"] = cached
    return cached


def _mlx_minimal_image_rel(ctx: _MLXCtx, pos: mx.array, cells: mx.array, center: mx.array) -> mx.array:
    X = ctx.X
    rel = pos - mx.take(center, X.batch, axis=0)
    if not X.any_pbc:
        return rel
    if X.center_image is not None:
        return rel - mx.einsum("ni,nij->nj", X.center_image, mx.take(cells, X.batch, axis=0))
    eye = mx.eye(3, dtype=ctx.dtype)
    safe = mx.where(X.gpbc[:, None, None], cells + _mlx_cell_fill(ctx), eye[None])
    inv = mx.stop_gradient(_mlx_inv3(safe))
    inv_a = mx.take(inv, X.batch, axis=0)
    frac = mx.einsum("ni,nij->nj", rel, inv_a)
    pbc_a = mx.take(X.pbc, X.batch, axis=0)
    shift = mx.stop_gradient(mx.round(frac) * pbc_a)
    return rel - mx.einsum("ni,nij->nj", shift, mx.take(cells, X.batch, axis=0))
