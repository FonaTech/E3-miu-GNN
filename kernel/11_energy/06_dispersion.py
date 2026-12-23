

@functools.lru_cache(maxsize=1)
def _d4_builtin():
    import base64, zlib
    raw = zlib.decompress(base64.b85decode(_D4_REFERENCE_DATA))
    if hashlib.sha256(raw).hexdigest() != _D4_TABLE_DIGEST:
        raise RuntimeError("Corrupt periodic D4(BJ) reference")
    values = np.frombuffer(raw, dtype="<f8")
    return values[:-23].reshape(103, 187), values[-23:]


def _d4_parameters(functional):
    if HAS_TAD_DFTD4:
        return tad_dftd4.get_params(method="d4", functional=functional)
    if functional not in _D4_BJ_DEFAULTS:
        raise RuntimeError(f"Install tad-dftd4 for {functional}. Built-in periodic D4(BJ) supports PBE, PBE0 and B3LYP.")
    return dict(_D4_BJ_DEFAULTS[functional])


def _require_molecular_d4():
    if not HAS_TAD_DFTD4:
        raise RuntimeError("Install tad-dftd4 for molecular D4 including ATM. Periodic D4(BJ) cannot replace it.")


# Do not cache differentiable variables.
@functools.lru_cache(maxsize=112)
def _d4_element_reference(z):
    if not HAS_TAD_DFTD4:
        table, _ = _d4_builtin()
        if not 1 <= z <= len(table):
            raise ValueError(f"No D4 reference for atomic number {z}")
        row = table[z-1]
        return (row[:5], row[5:12].astype(np.int64), row[12:19], row[19:26],
                row[26:].reshape(7,23), 6., 3.)
    from tad_dftd4.reference import d4 as ref
    from tad_dftd4.reference.d4.charge_eeq import clsq
    from tad_mctc.data.en import PAULING
    if z <= 0 or z >= len(ref.refc) or not bool(ref.refc[z].any()):
        raise ValueError(f"No D4 reference for atomic number {z}")
    dd = dict(device=torch.device("cpu"), dtype=torch.float64)
    with torch.no_grad():
        data = tad_dftd4.data
        atom = tad_dftd4.D4Model(torch.tensor([z]), **dd)
        scalars = [data.COV_D3(**dd)[z], PAULING(**dd)[z], data.R4R2(**dd)[z],
                   data.ZEFF(dd["device"])[z], data.GAM(**dd)[z] * atom.gc]
        # The imaginary-frequency table is linear in species count. It avoids
        # materializing a (N,N,7,7) tensor for a large dilute periodic cell.
        return (np.asarray(scalars, np.float64), ref.refc[z].numpy(), ref.refcovcn[z].numpy(),
                clsq[z].numpy(), atom._get_alpha()[0].numpy(), float(atom.wf), float(atom.ga))


@functools.lru_cache(maxsize=4)
def _d4_quadrature(n):
    if not HAS_TAD_DFTD4:
        _, weights = _d4_builtin()
        if n != weights.size:
            raise ValueError("Quadrature and D4 reference dimensions do not agree")
        return weights.copy()
    from tad_dftd4.utils import trapzd
    # Evaluate the library quadrature on Kronecker deltas, once per table.
    return trapzd(torch.eye(n, dtype=torch.float64)[:, None, :])[:, :, 0, 0].diag().numpy()


def _d4_periodic_layout(batch, numbers, xp, like, geometry=None):
    """Directed list including every self image except (i,i,0). Only indices are frozen."""
    geometry = geometry or PeriodicGeometry.from_batch(batch)
    axes = geometry.periodic_axes.detach().cpu().numpy()
    if not axes.any():
        return None
    xyz = batch.positions.detach().cpu().double().numpy()
    lattice = geometry.cell.detach().cpu().double().numpy()
    owner = batch.batch.detach().cpu().numpy()
    atoms = np.flatnonzero(axes.any(1)[owner])
    images, pairs = [], []
    # Up to a few hundred images can contribute in a small primitive cell.
    for g in np.flatnonzero(axes.any(1)):
        rows = np.flatnonzero(owner[atoms] == g)
        cell, pbc = lattice[g], axes[g]
        idx, shift = _band_image_pairs(xyz[atoms[rows]], cell.copy(), tuple(pbc), 15.)
        offset = np.zeros_like(shift)
        periodic = cell[pbc]
        offset[:, pbc] = np.rint(shift @ np.linalg.pinv(periodic))
        if not np.allclose(offset @ cell, shift, atol=1.e-6, rtol=0):
            raise ValueError("D4 lattice translations do not reconstruct the periodic image")
        images.append(offset)
        pairs.append(rows[idx])
    z, species = np.unique(numbers[atoms], return_inverse=True)
    ref = [_d4_element_reference(int(zi)) for zi in z]
    a = _ArrayOps(xp, like)
    tables = tuple(a.const(np.stack(column)) for column in tuple(zip(*ref))[:5])
    idx = np.concatenate(pairs, axis=1)
    edge_graph = owner[atoms[idx[0]]]
    return (a.index(atoms), a.index(species), a.index(idx[0]), a.index(idx[1]), a.index(edge_graph),
            a.const(np.concatenate(images)), tables, a.const(_d4_quadrature(tables[-1].shape[-1])),
            ref[0][5], ref[0][6])


def _periodic_d4_energy(layout, pos, cells, charges, c6_scale, params, xp):
    """D4(BJ) in atomic units with supplied charge and CN-dependent Casimir-Polder weights.

    The CN and energy switches have continuous first and second derivatives.
    No periodic ATM term or extrapolated tail. c6_scale affects diagnostics only.
    """
    a = _ArrayOps(xp, pos)
    n, ng = pos.shape[0], cells.shape[0]
    zero = xp.zeros_like(charges)
    out = dict(energy=a.const(np.zeros(ng)), atomic_c6=zero, atomic_polarizability=zero)
    if layout is None:
        return out
    atoms, types, i, j, owners, offset, tables, quadrature, wf, ga = layout
    basic, count, cn0, q0, alpha0 = tables
    bohr, hartree = D4DispersionLayer.BOHR_TO_ANGSTROM, D4DispersionLayer.HARTREE_TO_EV
    ns = atoms.shape[0]
    basic = basic[types]
    rcov, en, rr, zeff, gamma = (basic[:, k] for k in range(5))
    def switch(t):
        u = a.clip(5. * (1. - t), 0., 1.)
        return (u*u*u) * (10. + u*(6.*u-15.))
    if i.shape[0]:
        rij = pos[atoms[j]] - pos[atoms[i]] + a.sum(offset[:, :, None] * cells[owners], 1)
        r = xp.sqrt(a.sum(rij*rij, -1)) / bohr
        ratio = r / (rcov[i]+rcov[j])
        pair = 4.10451 * a.exp(-((xp.abs(en[i]-en[j])+19.08857)**2)/254.5553148552)
        cn = a.scatter(.5*(1.+a.erf(7.5*(1.-ratio)))*pair*switch(r/16.), i, ns)
    else:
        cn = zero[atoms]
    count = count[types]
    log_w = -wf*(cn[:, None]-cn0[types])**2
    # Reference degeneracy 3 carries a sum of three Gaussians.
    valid = count > 0
    lw = xp.where(valid, log_w, a.const(-1.e20))
    w = a.exp(lw-_bmax(lw, 1, xp)[:, None])
    g = a.exp(lw)
    w = xp.where(count == 3, w*(1.+g*(1.+g)), w)
    w = w/a.sum(w, 1)[:, None]
    qeff = zeff+charges[atoms]
    t = gamma[:, None]*(1.-(q0[types]+zeff[:, None])/a.floor(qeff[:, None], 1.e-12))
    zeta = a.exp(ga*(1.-a.exp(t)))
    alpha = a.sum((w*zeta)[:, :, None] * alpha0[types], 1)
    weighted = alpha*quadrature[None, :]
    c6 = a.sum(weighted*alpha, 1) * (hartree * bohr**6)
    if c6_scale is not None:
        c6 = c6*c6_scale[atoms]
    out["atomic_c6"] = a.scatter(c6, atoms, n)
    out["atomic_polarizability"] = a.scatter(alpha[:, 0] * bohr**3, atoms, n)
    if i.shape[0]:
        # Work in edge tiles. Never construct the dense all-atom C6 matrix.
        cij = a.concat([a.sum(weighted[i[s:s+32768]]*alpha[j[s:s+32768]], 1)
                        for s in range(0, i.shape[0], 32768)])
        rr2 = 3.*rr[i]*rr[j]
        d = float(params["a1"]) * xp.sqrt(rr2) + float(params["a2"])
        r2, d2 = r*r, d*d
        r6, d6 = r2*r2*r2, d2*d2*d2
        pair = float(params.get("s6", 1.))/(r6+d6) + float(params["s8"])*rr2/(r6*r2+d6*d2)
        out["energy"] = a.scatter(-.5*hartree*cij*pair*switch(r*(bohr/15.)), owners, ng)
    return out


def _molecular_d4_values(numbers, positions_bohr, charges, params, graph_index):
    """One charge distribution and coordination for the D4 pair energy and its atomic coefficients."""
    from tad_mctc.ncoord import cn_d4, erf_count

    model = tad_dftd4.D4Model(numbers, device=positions_bohr.device, dtype=positions_bohr.dtype)
    coordination = cn_d4(numbers, positions_bohr, counting_function=erf_count)
    e_atom = tad_dftd4.dftd4(
        numbers, positions_bohr, charges.sum(), params, q=charges,
        model=model, cn_function=lambda *_args, **_kwargs: coordination,
    )
    try:
        weights = model.weight_references(coordination, charges)
        c6 = torch.diagonal(model.get_atomic_c6(weights), dim1=-2, dim2=-1)
        alpha = model.get_polarizabilities(weights)
        if c6.shape != charges.shape or alpha.shape != charges.shape:
            raise ValueError("Expected one atomic C6 and polarizability per site.")
        if not bool((torch.isfinite(c6) & torch.isfinite(alpha)).all()):
            raise ValueError("Nonfinite molecular dispersion coefficient.")
    except Exception as exc:
        raise RuntimeError(
            f"Molecular D4 could not determine atomic C6 and polarizability for graph {graph_index}."
        ) from exc
    return e_atom.sum(), c6, alpha


class D4DispersionLayer(torch.nn.Module):
    """Molecular D4 with ATM and periodic D4(BJ) pair sums with learned charges."""
    _version = 2
    periodic = False

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        if getattr(self, "mode", "legacy") == "auto" and prefix+"type_zs" in state_dict:
            self.periodic = local_metadata.get("version", 1) >= 2
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if not self.periodic and hasattr(destination, "_metadata"):
            destination._metadata[prefix[:-1]]["version"] = 1

    BOHR_TO_ANGSTROM = 0.529177210903
    HARTREE_TO_EV = 27.211386245988

    def __init__(self, cfg: ModelConfig, type_zs: Sequence[int]):
        super().__init__()
        self.functional = str(cfg.d4_functional).lower()
        self.mode = getattr(cfg, "d4_periodic_mode", "legacy")
        self.periodic = self.mode != "legacy"
        self.register_buffer("type_zs", torch.tensor(list(type_zs), dtype=torch.long), persistent=True)
        self.params = _d4_parameters(self.functional)

    def forward(
        self,
        *,
        batch: Any,
        charges: torch.Tensor,
        c6_scale: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        num_graphs = _batch_num_graphs(batch)
        numbers_all = _batch_atomic_numbers(batch, self.type_zs)
        energies: List[torch.Tensor] = []
        c6_diag = torch.zeros_like(charges)
        d4_alpha = torch.zeros_like(charges)
        for graph_index in range(num_graphs):
            mask = batch.batch == graph_index
            _cell, graph_pbc = _graph_cell_pbc(batch, graph_index, num_graphs)
            if bool(torch.any(graph_pbc).detach().cpu()):
                energies.append(charges.new_zeros(()))
                continue
            _require_molecular_d4()
            numbers = numbers_all[mask]
            positions_bohr = batch.positions[mask] / self.BOHR_TO_ANGSTROM
            # tad-dftd4 uses double-precision tables. MPS transfers preserve the graph.
            output_device = positions_bohr.device
            device = "cpu" if output_device.type == "mps" else output_device
            energy, c6, alpha = _molecular_d4_values(
                numbers.to(device), positions_bohr.to(device), charges[mask].to(device),
                self.params, graph_index,
            )
            energies.append((energy * self.HARTREE_TO_EV).to(charges))
            converted_c6 = (c6 * self.HARTREE_TO_EV * self.BOHR_TO_ANGSTROM**6).to(charges)
            # Rescaling is local to the C6 observable. The energy uses the original D4 weights.
            if c6_scale is not None:
                converted_c6 = converted_c6 * c6_scale[mask]
            c6_diag[mask] = converted_c6
            d4_alpha[mask] = alpha.to(charges) * self.BOHR_TO_ANGSTROM**3
        result = dict(energy=torch.stack(energies), atomic_c6=c6_diag, atomic_polarizability=d4_alpha)
        if self.periodic:
            geo = PeriodicGeometry.from_batch(batch)
            layout = _d4_periodic_layout(batch, numbers_all.detach().cpu().numpy(), torch, charges, geo)
            if layout is not None:
                extra = _periodic_d4_energy(layout, batch.positions, geo.cell, charges, c6_scale, self.params, torch)
                result = {k: v + extra[k] for k, v in result.items()}
        return result
