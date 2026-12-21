

def _mlx_mixed_terms(ctx: _MLXCtx, pos0, strain, spins, external_field, flags: _MLXMixedFlags, *,
                     deferred=None):
    X, spec = ctx.X, ctx.spec
    B, N = X.n_graphs, X.n_atoms
    dtype = ctx.dtype
    pos, cells, shifts = _mlx_deform(ctx, pos0, strain)
    geo = _mlx_make_geometry(ctx, pos, cells, shifts)
    field = external_field * spec.field_scale
    field_static = bool(spec.film_zero_field and flags.use_domain and spec.qeq is not None)
    reference_field = mx.zeros_like(field) if field_static else field
    one_graph = mx.ones((B,), dtype=dtype)
    act_d = act_p = act_x = one_graph
    act_s = one_graph if flags.use_spin else mx.zeros_like(one_graph)
    film_condition = None
    film_activity = None
    if spec.enable_film:
        film_condition = mx.zeros((N, 4), dtype=dtype)
        film_activity = mx.take(mx.maximum(act_d, act_s), X.batch, axis=0)[:, None]
    n_steps = max(1, int(spec.coupling_iterations))
    coupled = spec.enable_film and flags.use_response_terms and (flags.use_domain or flags.use_spin)
    # Freeze only parameters in the early fixed-point iterations. Derivatives
    # of those iterations with respect to field, strain and positions remain exact.
    lagged = (replace(ctx, P={name: mx.stop_gradient(value) for name, value in ctx.P.items()})
              if coupled and flags.phantom_feedback and n_steps > 1 else ctx)
    features = _mlx_shared_features(lagged, spec.ground, geo, film_condition, film_activity)
    def read_local_energy(assembly,values):
        return spec.socket_plan.run(1,{"pes_core":lambda:_mlx_ground_forward(
            assembly,geo,film_condition,film_activity,features=values)[0]})["pes_core"]
    e_pes = read_local_energy(lagged,features)
    comps = _mlx_response_components(lagged, geo, film_condition, film_activity, features=features)
    domain, spin = _mlx_domain_and_spin(lagged, geo, comps, pos, cells, spins, reference_field, flags, act_d, act_s,
                                        features=features)
    ctx.qeq_geometry = lagged.qeq_geometry

    coupling_residual = mx.zeros((B,), dtype=dtype)
    electric_residual = mx.zeros_like(coupling_residual)
    spin_residual = mx.zeros_like(coupling_residual)
    if coupled:
        previous_q = domain["charges"]
        previous_potential = domain["potential"]
        previous_m = spin["magnetic_moments"]
        domain_atom = mx.take(act_d, X.batch, axis=0) * float(flags.use_domain)
        spin_atom = mx.take(act_s, X.batch, axis=0)
        for step in range(n_steps):
            step_ctx = ctx if step == n_steps - 1 else lagged
            q_cond = mx.tanh(previous_q) * domain_atom
            potential_cond = mx.tanh(previous_potential / 10.0) * domain_atom
            spin_norm2 = _mlx_smooth_scalar_bound(mx.sum(spins * spins, axis=-1), max_abs=4.0) * spin_atom
            spin_pair = _mlx_smooth_scalar_bound(_mlx_spin_condition(ctx, geo, spins), max_abs=4.0) * spin_atom
            film_condition = mx.stack([q_cond, potential_cond, spin_norm2, spin_pair], axis=-1)
            step_features = _mlx_shared_features(step_ctx, spec.ground, geo, film_condition, film_activity)
            new_e_pes = read_local_energy(step_ctx,step_features)
            new_comps = _mlx_response_components(step_ctx, geo, film_condition, film_activity,
                                                 features=step_features)
            new_domain, new_spin = _mlx_domain_and_spin(step_ctx, geo, new_comps, pos, cells, spins, reference_field, flags, act_d, act_s,
                                                        features=step_features)
            q_delta = mx.abs(new_domain["charges"] - previous_q) * domain_atom
            m_delta = mx.sqrt(mx.sum(mx.square(new_spin["magnetic_moments"] - previous_m), axis=-1)) * spin_atom
            new_electric = X.graph_seg.mean(q_delta)
            new_spin_res = X.graph_seg.mean(m_delta)
            new_coupling = mx.maximum(new_electric, new_spin_res)
            new_previous_q = 0.5 * previous_q + 0.5 * new_domain["charges"]
            new_previous_m = 0.5 * previous_m + 0.5 * new_spin["magnetic_moments"]
            e_pes, comps, domain, spin = new_e_pes, new_comps, new_domain, new_spin
            features = step_features
            electric_residual, spin_residual, coupling_residual = new_electric, new_spin_res, new_coupling
            previous_q, previous_m = new_previous_q, new_previous_m
            potential = new_domain["potential"]
            previous_potential = .5 * (previous_potential + potential) if spec.periodic_charge_flow else potential

    baseline_charges = domain["charges"]
    if field_static:
        domain, _ = _mlx_domain_and_spin(ctx, geo, comps, pos, cells, spins, field,
                                        replace(flags, use_spin=False), act_d, act_s,
                                        features=features)

    if spec.has_wavefunction and flags.use_response_terms:
        orbital = _mlx_wavefunction_forward(ctx, comps["scalar_features"])
    else:
        orbital = mx.zeros((B, spec.waloss_dim, spec.waloss_dim), dtype=dtype)
    charges = domain["charges"]
    atomic_dipoles = comps["atomic_dipoles"]
    atomic_alpha = comps["atomic_polarizability"]
    alpha = comps["polarizability"]
    zero_graph = mx.zeros((B,), dtype=dtype)
    af = spec.alpha_factor
    pol_atom = mx.take(act_p, X.batch, axis=0)
    def solve_pol():
        if flags.use_polarization and spec.deq is not None:
            pol = _mlx_polarization_forward(ctx, atomic_alpha, baseline_charges, atomic_dipoles, pos, cells, field)
            pol["induced_dipoles"] = pol["induced_dipoles"] * pol_atom[:, None]
            for name in ("energy", "residual", "iterations", "stability_shift"):
                pol[name] = pol[name] * act_p
        else:
            pol = _induced_energy(atomic_alpha,alpha,field,X.batch,act_p if flags.use_response_terms else zero_graph,af,mx)
        return pol

    def solve_d4():
        if flags.use_dispersion and ctx.d4_bridge is not None:
            d4 = ctx.d4_bridge(ctx, pos, baseline_charges, comps["c6_scale"])
            if X.extras.get("periodic_d4") is not None:
                periodic = _periodic_d4_energy(X.extras["periodic_d4"], pos, cells, baseline_charges,
                                               comps["c6_scale"], ctx.d4_bridge.module.params, mx)
                d4 = {k: v+periodic[k] for k,v in d4.items()}
            d4["energy"] = d4["energy"] * act_x
            disp_atom = mx.take(act_x, X.batch, axis=0)
            d4["atomic_c6"] = d4["atomic_c6"] * disp_atom
            d4["atomic_polarizability"] = d4["atomic_polarizability"] * disp_atom
        else:
            d4 = dict(energy=zero_graph, atomic_c6=mx.zeros_like(charges), atomic_polarizability=mx.zeros_like(charges))
        return d4

    pol, d4 = spec.socket_plan.response_energy(solve_pol, solve_d4)
    induced = pol["induced_dipoles"]
    center = X.graph_seg.mean(pos)
    rel = _mlx_minimal_image_rel(ctx, pos, cells, center)
    mu_permanent = X.graph_seg.sum(atomic_dipoles)
    mu_charge = X.graph_seg.sum(rel * charges[:, None])
    if not spec.periodic_charge_displacement:
        mu_charge = mu_charge * (~X.gpbc)[:, None]
    e_response = zero_graph
    if flags.use_response_terms:
        electric_activity = mx.maximum(act_d, act_p)
        e_response = _permanent_field_energy(mu_permanent,field,electric_activity,pol["energy"],mx,
                                              mu_charge if spec.qeq is None or not flags.use_domain else None)

    e_qeq = domain["energy_local"] if flags.use_domain else zero_graph
    e_pme = domain["energy_coulomb"] if flags.use_domain else zero_graph
    e_spin = spin["energy"] if flags.use_spin else zero_graph
    e_total = _hamiltonian_energy(e_pes,e_qeq,e_pme,d4["energy"],e_spin,e_response)
    if spec.elastic_active:
        elastic = spec.socket_plan.run(2,{"elastic_mechanics":lambda:
            _mlx_elastic_forward(ctx,geo,features,cells)},("pes_core",))["elastic_mechanics"]
    else:
        elastic = dict(
            elastic_tensor=mx.zeros((B, 3, 3, 3, 3), dtype=dtype),
            elastic_voigt=mx.zeros((B, 6, 6), dtype=dtype),
            stiffness_sheet=mx.zeros((B, 3, 3), dtype=dtype),
        )
    out = dict(
        energy=e_total, energy_short=e_pes, energy_qeq=e_qeq, energy_pme=e_pme, energy_d4=d4["energy"],
        energy_spin=e_spin, energy_response=e_response, charges=charges,
        atomic_dipoles=atomic_dipoles, induced_dipoles=induced, atomic_polarizability=atomic_alpha,
        c6=d4["atomic_c6"], orbital_hamiltonian=orbital, Di=spin["Di"],
        magnetic_moments=spin["magnetic_moments"], qeq_residual=domain["residual"],
        qeq_stability_shift=domain["stability_shift"], deq_residual=pol["residual"],
        deq_iterations=pol["iterations"], deq_stability_shift=pol["stability_shift"],
        coupling_residual=coupling_residual, coupling_residual_electric=electric_residual,
        coupling_residual_spin=spin_residual, domain_activity=act_d, polarization_activity=act_p,
        dispersion_activity=act_x, spin_activity=act_s,
        _stress_l2_energy=e_qeq + e_pme + e_response,
    )
    out.update(elastic)
    out["binding_energy_areal"] = _mlx_binding(ctx, features, cells, geo)
    if spec.standalone_static_em:
        prefix = "socket_modules.static_em"
        s = features["s"]
        pooled = X.graph_seg.mean(s)
        local = mx.sum(features["t2"] * ctx.P[prefix + ".l2_mix"][None, :, None], axis=1)
        coeff = X.graph_seg.mean(mx.tanh(_mlx_linear(ctx.P, prefix + ".l2_atom", s)) * local)
        eye = mx.eye(3, dtype=dtype)
        parallel = _mlx_periodic_geometry(ctx, cells, geo)[0]
        out["alpha_static"] = StaticEMSocket._gram(
            _mlx_mlp(ctx.P, prefix + ".scalar", pooled),
            mx.tanh(_mlx_linear(ctx.P, prefix + ".tensor_scale", pooled)), coeff,
            ctx.P.get(prefix + ".st_basis", ctx.st_basis), eye - parallel, eye, mx)
    if spec.optical_sockets or (spec.band_active and "band_layout" in X.extras):
        inputs = (ctx, features, pos, cells, spin["magnetic_moments"] if flags.use_spin else None, geo)
        if deferred is None:
            _mlx_spectral_readouts(out, *inputs)
        else:
            deferred["spectral"] = inputs
    if spin.get("Jij") is not None:
        out["_Jij"] = spin["Jij"]
        out["_DMIij"] = spin["DMIij"]
        out["_pair_valid"] = spin["pair_valid"]
        valid = spin["pair_valid"]
        pair_graph = spin["pair_graph"]
        count = mx.zeros((B,), dtype=dtype).at[pair_graph].add(valid)
        count = mx.maximum(count, 1.0)
        out["J_effective"] = mx.zeros((B,), dtype=dtype).at[pair_graph].add(spin["Jij"] * valid) / count
        out["DMI_effective"] = mx.zeros((B, 3), dtype=dtype).at[pair_graph].add(spin["DMIij"] * valid[:, None]) / count[:, None]
    else:
        out["J_effective"] = zero_graph
        out["DMI_effective"] = mx.zeros((B, 3), dtype=dtype)
    out["Di_effective"] = X.graph_seg.mean(spin["Di"])
    return out


# --------------------------------------------------------------------------
# MLX engine: execution, autograd bridge, and frontend binding.
#
# MLX execution engine attached transparently to a Torch E3-miu-GNN model.
#
# The frontend keeps its Torch model object (configuration, checkpoints,
# optimizer, loss code). Once ``resolve_device('mlx')`` selects this engine,
# ``model.forward`` dispatches here through ``_mlx_forward``, which binds an
# engine on first use: weights are mirrored by name, the batch is converted
# once, every observable is computed natively in MLX, and the result dict
# carries the exact Torch schema (keys, order, shapes, dtypes).
#
# In training mode the outputs are tied back to the Torch parameters through
# a ``torch.autograd.Function`` whose backward is an MLX vector-Jacobian
# product. Torch losses, gradient clipping, optimizers, schedulers and
# bad-sample handling therefore run unchanged; only the arithmetic moves to
# MLX.
# --------------------------------------------------------------------------

_MLX_DUAL_KEYS: Tuple[str, ...] = (
    "energy", "forces", "stress", "stress_sheet", "stress_wire",
    "stress_l1", "stress_l2", "stress_l3",
    "stress_dispersion", "magnetoelastic_stress", "dipole", "polarizability",
    "charges", "atomic_dipoles", "atomic_polarizability", "bec", "piezoelectric",
    "orbital_hamiltonian",
)

_MLX_MIXED_BASE_EXTRA_KEYS: Tuple[str, ...] = (
    "energy_short", "energy_qeq", "energy_pme", "energy_d4", "energy_spin",
    "energy_response", "induced_dipoles", "atomic_polarizability", "c6", "Jij", "Di",
    "DMIij", "spin_pair_index", "J_effective", "Di_effective", "DMI_effective",
    "magnetic_moments", "effective_field", "qeq_residual", "qeq_stability_shift",
    "deq_residual", "deq_iterations", "deq_stability_shift", "coupling_residual",
    "coupling_residual_electric", "coupling_residual_spin", "domain_activity",
    "polarization_activity", "dispersion_activity", "spin_activity",
)

_MLX_MIXED_KEYS: Tuple[str, ...] = (
    "energy", "forces", "stress", "stress_sheet", "stress_wire",
    "stress_l1", "stress_l2", "stress_l3",
    "stress_dispersion", "magnetoelastic_stress", "energy_short", "energy_qeq",
    "energy_pme", "energy_d4", "energy_spin", "energy_response", "charges", "dipole",
    "polarizability", "atomic_dipoles", "induced_dipoles", "atomic_polarizability", "c6",
    "bec", "piezoelectric", "orbital_hamiltonian", "Jij", "Di", "DMIij",
    "spin_pair_index", "J_effective", "Di_effective", "DMI_effective",
    "magnetic_moments", "effective_field", "qeq_residual", "qeq_stability_shift",
    "deq_residual", "deq_iterations", "deq_stability_shift", "coupling_residual",
    "coupling_residual_electric", "coupling_residual_spin", "domain_activity",
    "polarization_activity", "dispersion_activity", "spin_activity",
)

# Outputs that never carry parameter gradients in the Torch engine.
_MLX_CONSTANT_OUTPUTS = frozenset({
    "deq_iterations", "domain_activity", "polarization_activity",
    "dispersion_activity", "spin_activity",
})

_MLX_DUAL_OPTIONS = frozenset({
    "training", "compute_forces", "compute_stress", "compute_bec",
    "compute_piezoelectric", "compute_stress_components", "compute_magnetoelastic",
    "use_response_terms", "retain_graph", "use_response",
})
_MLX_MIXED_OPTIONS = _MLX_DUAL_OPTIONS | frozenset({
    "use_domain_terms", "use_polarization_terms", "use_dispersion_terms",
    "use_spin_terms", "label_aware_coupling", "compute_dipole",
    "compute_polarizability", "compute_effective_field", "optics_grids",
})


@dataclass(frozen=True)
class _MLXRequest:
    training: bool
    forces: bool
    stress: bool
    bec: bool
    piezo: bool
    components: bool
    magneto: bool
    strain: bool
    dipole: bool = False
    polarizability: bool = False
    effective_field: bool = False


def _mlx_np_dtype(dtype) -> Any:
    return np.float64 if dtype == mx.float64 else np.float32


def _mlx_to_mx(tensor: torch.Tensor, dtype=None) -> mx.array:
    value = tensor.detach()
    if value.device.type != "cpu":
        value = value.cpu()
    if value.dtype == torch.bfloat16:
        value = value.to(torch.float32)
    array = value.numpy()
    if dtype is not None:
        return mx.array(np.ascontiguousarray(array), dtype=dtype)
    if array.dtype == np.float64:
        return mx.array(np.ascontiguousarray(array), dtype=mx.float64)
    if array.dtype == np.int64:
        return mx.array(np.ascontiguousarray(array.astype(np.int32)), dtype=mx.int32)
    return mx.array(np.ascontiguousarray(array))


# Outputs that Torch leaves attached to the live energy graph in eval mode
# (grad enabled, ``positions.requires_grad``).  Those actually produced for
# a given model config are tethered dynamically by _MLXEngine._forward.


def _mlx_to_torch(array: mx.array, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    values = np.array(array, copy=False) if array.dtype != mx.bfloat16 else np.array(array.astype(mx.float32))
    out = torch.from_numpy(np.ascontiguousarray(values))
    if out.is_floating_point() and out.dtype != dtype:
        out = out.to(dtype)
    if device.type != "cpu":
        out = out.to(device)
    return out


# --------------------------------------------------------------------------
# MLX engine: randomness.
# --------------------------------------------------------------------------
class _MLXAugmentationTape:
    """Replays PeriodicTableEmbedder augmentation draws across MLX re-traces.

    Draws are taken from Torch's own CPU generator in exactly the order the
    Torch module would consume them, then reused by every MLX evaluation of the
    same logical forward (observable jobs, backward recomputation).
    """

    def __init__(self, dtype, torch_dtype):
        self.dtype = dtype
        self.torch_dtype = torch_dtype
        self.streams: Dict[str, List[Dict[str, mx.array]]] = dict()
        self.cursor: Dict[str, int] = dict()
        self.active = "main"

    def begin(self, stream: str) -> None:
        self.active = stream
        self.cursor[stream] = 0

    def __call__(self, prefix: str, n: int, max_z: int, spec: Dict[str, Any]):
        tape = self.streams.setdefault(self.active, [])
        index = self.cursor.get(self.active, 0)
        self.cursor[self.active] = index + 1
        if index < len(tape):
            return tape[index]
        draw: Dict[str, mx.array] = dict()
        mask = (torch.rand((n,)) < float(spec["aug_prob"])).view(-1, 1)
        draw["mask"] = mx.array(mask.numpy())
        n_feat = int(spec["n_feat"])
        if spec["aug_mix_max"] > 0.0:
            idx2 = torch.randint(low=0, high=int(max_z), size=(n,))
            lam = torch.rand((n, 1)) * float(min(1.0, spec["aug_mix_max"]))
            draw["idx2"] = mx.array(idx2.numpy().astype(np.int32))
            draw["lam"] = mx.array(lam.to(self.torch_dtype).numpy(), dtype=self.dtype)
            # Torch forms (1 - lam) in lam's own (default) dtype before promotion.
            draw["one_minus_lam"] = mx.array((1.0 - lam).to(self.torch_dtype).numpy(), dtype=self.dtype)
        if spec["aug_noise_std"] > 0.0:
            noise = float(spec["aug_noise_std"]) * torch.randn((n, n_feat), dtype=self.torch_dtype)
            draw["noise"] = mx.array(noise.numpy(), dtype=self.dtype)
        tape.append(draw)
        return draw


# --------------------------------------------------------------------------
# MLX engine: D4 bridge.
# --------------------------------------------------------------------------
class _MLXD4Bridge:
    """Molecular DFT-D4 through tad-dftd4 with MLX-differentiable wrappers.

    Torch autograd on the host supplies derivatives up to third order,
    including parameter gradients of the field Hessian when charges respond.
    """

    BOHR = 0.529177210903
    HARTREE = 27.211386245988

    def __init__(self, torch_d4: Any, backend: Any):
        self.module = torch_d4
        self.backend = backend

    def _numbers(self, X: _MLXGraphInputs) -> np.ndarray:
        if X.atomic_numbers_np is not None:
            return X.atomic_numbers_np
        zs = self.module.type_zs.detach().cpu().numpy().astype(np.int64)
        types = np.array(X.atom_types, copy=False).astype(np.int64)
        return zs[types]

    def __call__(self, ctx: Any, pos: mx.array, charges: mx.array, c6_scale: mx.array) -> Dict[str, mx.array]:
        X = ctx.X
        graph_ids = [g for g in range(X.n_graphs) if not X.graph_any_pbc[g]]
        if not graph_ids:
            return dict(energy=mx.zeros((X.n_graphs,), dtype=ctx.dtype),
                        atomic_c6=mx.zeros_like(charges),
                        atomic_polarizability=mx.zeros_like(charges))
        _require_molecular_d4()
        tdt = torch.float64 if ctx.dtype == mx.float64 else torch.float32
        numbers = torch.as_tensor(self._numbers(X), dtype=torch.long)
        groups = [np.flatnonzero(X.batch_np == g) for g in graph_ids]
        params = self.module.params
        n_graphs = X.n_graphs
        bohr = self.BOHR
        hartree = self.HARTREE
        mxd = ctx.dtype

        def energy_torch(pos_t: torch.Tensor, q_t: torch.Tensor) -> torch.Tensor:
            rows = [torch.zeros((), dtype=tdt) for _ in range(n_graphs)]
            for g, idx in zip(graph_ids, groups):
                index = torch.as_tensor(idx, dtype=torch.long)
                q_g = q_t[index]
                e_atom = tad_dftd4.dftd4(numbers[index], pos_t[index] / bohr, torch.sum(q_g), params, q=q_g)
                rows[g] = (torch.sum(e_atom) * hartree).to(tdt)
            return torch.stack(rows)

        def tt(array: mx.array) -> torch.Tensor:
            return torch.from_numpy(np.array(array)).to(tdt)

        def tm(tensor: Optional[torch.Tensor], like: mx.array) -> mx.array:
            if tensor is None:
                return mx.zeros_like(like)
            return mx.array(tensor.detach().numpy(), dtype=mxd)

        @mx.custom_function
        def d4_grad(pos_a, q_a, cot_a):
            with torch.enable_grad():
                p = tt(pos_a).requires_grad_(True)
                q = tt(q_a).requires_grad_(True)
                energy = energy_torch(p, q)
                gp, gq = torch.autograd.grad(energy, [p, q], grad_outputs=tt(cot_a), allow_unused=True)
            return tm(gp, pos_a), tm(gq, q_a)

        def d4_grad_vjp_torch(pos, q, cot, pos_vector, charge_vector, *, create_graph):
            energy = energy_torch(pos, q)
            gp, gq = torch.autograd.grad(
                energy, (pos, q), grad_outputs=cot, create_graph=True, allow_unused=True
            )
            total = torch.sum(gp * pos_vector) if gp is not None else pos.new_zeros(())
            if gq is not None:
                total = total + torch.sum(gq * charge_vector)
            if not total.requires_grad:
                return None, None, None
            return torch.autograd.grad(
                total, (pos, q, cot), create_graph=create_graph, allow_unused=True
            )

        @mx.custom_function
        def d4_hvp(pos_a, q_a, cot_a, c_pos, c_q):
            with torch.enable_grad():
                p, q, c = (tt(a).requires_grad_(True) for a in (pos_a, q_a, cot_a))
                hp, hq, hc = d4_grad_vjp_torch(p, q, c, tt(c_pos), tt(c_q), create_graph=False)
            return tm(hp, pos_a), tm(hq, q_a), tm(hc, cot_a)

        @d4_hvp.vjp
        def _d4_hvp_vjp(primals, cotangents, outputs):
            with torch.enable_grad():
                inputs = tuple(tt(a).requires_grad_(True) for a in primals)
                hp, hq, hc = d4_grad_vjp_torch(*inputs, create_graph=True)
                terms = [torch.sum(h * tt(v)) for h, v in zip((hp, hq, hc), cotangents)
                         if h is not None and h.requires_grad]
                result = torch.autograd.grad(sum(terms), inputs, allow_unused=True) if terms else (None,) * len(inputs)
            return tuple(tm(value, array) for value, array in zip(result, primals))

        @d4_grad.vjp
        def _d4_grad_vjp(primals, cotangents, outputs):
            return d4_hvp(*primals, *cotangents)

        @mx.custom_function
        def d4_energy(pos_a, q_a):
            with torch.no_grad():
                return mx.array(energy_torch(tt(pos_a), tt(q_a)).numpy(), dtype=mxd)

        @d4_energy.vjp
        def _d4_energy_vjp(primals, cotangent, output):
            pos_a, q_a = primals
            cot = cotangent[0] if isinstance(cotangent, (list, tuple)) else cotangent
            return d4_grad(pos_a, q_a, cot)

        energy = d4_energy(pos, charges)
        c6_const = np.zeros((X.n_atoms,), dtype=np.float64)
        alpha_const = np.zeros((X.n_atoms,), dtype=np.float64)
        pos_host = np.array(mx.stop_gradient(pos)).astype(np.float64)
        q_host = np.array(mx.stop_gradient(charges)).astype(np.float64)
        for idx in groups:
            try:
                index = torch.as_tensor(idx, dtype=torch.long)
                p_g = torch.as_tensor(pos_host[idx], dtype=tdt) / bohr
                q_sum = torch.as_tensor(q_host[idx].sum(), dtype=tdt)
                _cn, _qref, c6, alpha = tad_dftd4.get_properties(numbers[index], p_g, q_sum)
                diag = torch.diagonal(c6, dim1=-2, dim2=-1) * hartree * bohr ** 6
                c6_const[idx] = diag.to(tdt).detach().numpy()
                alpha_const[idx] = (alpha.to(tdt) * bohr ** 3).detach().numpy()
            except Exception:
                pass
        np_dt = _mlx_np_dtype(mxd)
        return dict(
            energy=energy,
            atomic_c6=mx.array(c6_const.astype(np_dt), dtype=mxd) * c6_scale,
            atomic_polarizability=mx.array(alpha_const.astype(np_dt), dtype=mxd),
        )


# --------------------------------------------------------------------------
# MLX engine: core compute.
# --------------------------------------------------------------------------
def _mlx_tree_arrays(tree: Any) -> List[mx.array]:
    found: List[mx.array] = []
    stack = [tree]
    while stack:
        value = stack.pop()
        if isinstance(value, mx.array):
            found.append(value)
        elif isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
    return found


def _mlx_stress_from_gradient(gradient: mx.array, X: _MLXGraphInputs) -> mx.array:
    return _l1_volume_stress(gradient, X.volumes, X.eligible, mx)


def _mlx_sheet_stress_from_gradient(gradient: mx.array, X: _MLXGraphInputs) -> mx.array:
    return _l1_sheet_stress(gradient, X.sheet_area, X.sheet_eligible, mx)


def _mlx_wire_stress_from_gradient(gradient: mx.array, X: _MLXGraphInputs) -> mx.array:
    return _l1_wire_stress(gradient, X.wire_length, X.wire_eligible, mx)


_MLX_CHARGE_BEC_BLOCK = 12  # scalar VJPs, same ceiling as four three-axis seeds
