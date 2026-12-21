

class _EPCStretchChart:
    """Identifiable longitudinal vertex derivatives of a fixed crystal.

    Compress the radial functions on the observed bonds, separately for
    even and odd endpoint exchange. The orbital table, translated partner,
    displacement and electronic phase conventions are those of the forward
    kernel. No band derivative, oscillator strength or mode is refitted.
    """
    def __init__(self, w, workspace):
        w._current_snapshot()
        head = w.model.socket_modules["epc_socket"]
        n, xp, band, row = w.n, w.xp, w.row, w.epc
        if row is None or not band.orthogonal or _epc_mode(w.model.cfg.epc_ad_mode) != "head":
            raise ValueError("Use an orthogonal head-mode EPC snapshot for a frozen vertex fit")
        if head.bond_response.dtype != torch.float64 or not head.bond_response.requires_grad:
            raise ValueError("A fixed response fit requires FP64 and a trainable bond_response")
        source, dest = np.divmod(band.pairs[n:], n)
        ids = row.records[n:]
        if not len(ids):
            raise ValueError("No bond-length coefficients are observable on an empty graph")
        if len(ids) != len(source):
            raise ValueError("Incompatible band and EPC edge lists")
        # row.partner refers to three-centre perturbations. Pair the
        # electronic edges themselves, retaining translated self-images.
        offset = band.offset[n:]
        lookup = {(i,j,*r):e for e,(i,j,r) in enumerate(zip(source, dest, offset))}
        rev = np.asarray([lookup.get((j,i,*(-r)), -1) for i,j,r in zip(source, dest, offset)])
        if (np.any(rev < 0) or np.any(rev >= len(ids)) or not np.array_equal(source[rev], dest)
                or np.any(offset[rev]+offset)):
            raise ValueError("A response fit needs all translated reverse bonds")
        pos = _mlx_numpy_of(w.positions)
        vec = pos[dest]-pos[source]+offset@w.cell
        r = np.linalg.norm(vec, axis=1)
        u = _mlx_numpy_of(w.out["_epc_unit"])[ids]
        if not np.allclose(r[:,None]*u, vec, atol=1.e-9, rtol=1.e-9):
            raise ValueError("Reference geometry changed after forming the electronic snapshot")
        _, pieces, table, angular = _two_centre_tables(head.shells)
        k, width = head.bond_response.shape
        d = w.d//(2 if head.soc else 1)
        h = head.bond_contrast.shape[0]
        if (16*len(ids)*(k*h+6*width*w.d**2)+64*w.size**2*3*n > workspace):
            raise MemoryError("Bond chart exceeds workspace_mib. Use sampled q training for this cell.")
        with w._scope():
            radial = _bond_radial_basis(_barray(r, w.h, xp), head.radius, k, xp)
            base = _mlx_numpy_of(radial)
            env = _mlx_numpy_of(w._epc_env)
        x = env[source]-env[dest]
        # SVD is a host-side preconditioner in both cases. Ignore roundoff
        # differences of sites related by translations or point symmetry.
        designs = [base]
        if head.bond_contrast.requires_grad and np.max(np.abs(x)) > 1.e-10:
            designs.append((x[:,:,None]*base[:,None,:]).reshape(len(r), -1))
        self.maps, self.blocks = {}, []
        start = 0
        harmonics = []
        powers = np.ones((len(r), 1))
        order = 0
        for l, copies, tensor in pieces:
            while order < l:
                powers = (powers[:,:,None]*u[:,None,:]).reshape(len(r), -1)
                order += 1
            stop = start+(2*l+1)*copies
            block = table[start:stop].reshape(copies, 2*l+1, d*d)
            harmonics.append(np.einsum("el,tlc->etc", powers@tensor.T, block))
            start = stop
        b = np.concatenate(harmonics, axis=1).reshape(len(r), len(angular), d, d)
        ligand = .5*(b+b.swapaxes(-1,-2))
        total = 0
        for odd, raw in enumerate(designs):
            _, sv, right = np.linalg.svd(raw, full_matrices=False)
            right = right[sv > max(1.e-10, 1.e-10*sv[0])]
            if not len(right):
                continue
            name = "bond_contrast" if odd else "bond_response"
            self.maps[name] = right, slice(total, total+len(right)*width)
            total += len(right)*width
            scale = (raw@right.T)*_epc_stretch_scale(r)[:,None]
            other = b[rev].swapaxes(-1,-2)
            directed = .5*(b-other) if odd else .5*(b+other)
            orbital = np.stack((directed, ligand), axis=1)
            if head.soc:
                orbital = np.kron(orbital, np.eye(2))
            self.blocks.append((scale, orbital))
        if not total or 96*total**2 > workspace:
            raise MemoryError("Empty or oversized EPC response chart. Use the sampled trainer instead.")
        self.rank = total
        self.source, self.dest, self.offset, self.u = source, dest, offset, u
        self.n, self.d, self.masses = n, w.d, row.masses

    def lift(self, change, head):
        data = {}
        for name, (basis, span) in self.maps.items():
            param = getattr(head, name)
            raw = basis.T@change[span].reshape(len(basis), -1)
            data[name] = torch.as_tensor(raw, dtype=param.dtype, device=param.device).reshape_as(param)
        return data

    def incident(self, k, initial):
        """Contract initial states once per k. Storage independent of the q grid."""
        source, dest = self.source, self.dest
        ci = initial.reshape(self.n, self.d, -1)
        phase = np.exp((2j*np.pi)*(self.offset@k))
        arms = np.stack((phase[:,None,None]*ci[dest], ci[source]), axis=1)
        return [np.einsum("eplab,epbi->eplai", b, arms).reshape(len(source), -1, self.d, ci.shape[-1])
                for _,b in self.blocks]

    def directions(self, incident, final, q, modes, omega):
        """Jacobian in eV, with layout (mode, final, initial, parameter)."""
        s, t = self.source, self.dest
        phase = np.exp((2j*np.pi)*(self.offset@q))
        disp = (modes[...,0]+1j*modes[...,1])/np.sqrt(self.masses)[None,:,None]
        along = np.sum((disp[:,t]*phase[None,:,None]-disp[:,s])*self.u[None], axis=-1)
        along *= (_PHONON_EV/np.sqrt(2.*omega))[:, None]
        left = final.reshape(self.n, self.d, -1).conj()[s]
        arrays = []
        for prod, (phi, _) in zip(incident, self.blocks):
            ev = np.einsum("eaf,elai->efil", left, prod)
            changes = (along[:,:,None]*phi[None]).transpose(0,2,1)
            delta = changes @ ev.reshape(len(s), -1)
            delta = delta.reshape(len(omega), phi.shape[1], *ev.shape[1:])
            arrays.append(delta.transpose(0,2,3,1,4).reshape(len(omega), *ev.shape[1:3], -1))
        return np.concatenate(arrays, axis=-1)


def _epc_trace_axis(levels, cols, ref_group, tol):
    """Join measured and predicted degenerate spaces. Reject clipped orbits."""
    group = np.cumsum(np.r_[0, np.diff(levels) >= tol])
    ids = group[cols].copy()
    if ref_group is not None:
        ref_group = np.asarray(ref_group)
        if ref_group.shape != ids.shape or not np.isfinite(ref_group).all():
            raise ValueError("EPC multiplet IDs do not match the measured frame")
        # Merging both equivalence relations also covers measured splittings
        # that a trial Hamiltonian has not resolved yet.
        for num in np.unique(ref_group):
            members = ids[ref_group == num]
            if np.any(members != members[0]):
                ids[np.isin(ids, members)] = members[0]
    full = np.bincount(group)
    observed = np.bincount(group[cols], minlength=len(full))
    return np.unique(ids, return_inverse=True)[1].ravel(), (observed == full)[group[cols]]


def _epc_training_tiles(w, chart, record, pair, q_chunk, min_mev, workspace):
    """Emit complete measured traces. Never take an amplitude's absolute phase as a label."""
    inp = record.inputs
    if record.epc_range not in ("short", "total"):
        raise ValueError("An EPC calibration requires a declared short or total convention")
    if "epc_g_mev" not in record.targets:
        raise ValueError("A calibration observation must contain a vertex label")
    raw, mask = record.targets["epc_g_mev"]
    raw, mask = np.asarray(raw), np.asarray(mask, bool)
    k, q = (np.asarray(inp[x], dtype=float) for x in ("k_points", "q_points"))
    for grid in (k,q):
        if (grid.ndim != 2 or grid.shape[1] != 3 or not np.isfinite(grid).all() or
                np.any(np.abs(grid[:,~w.pbc]) > 1.e-9)):
            raise ValueError("Crystal momenta must lie in the periodic subspace")
    if "masses_amu" in inp and not np.allclose(np.ravel(inp["masses_amu"]), w.masses, rtol=1.e-9):
        raise ValueError("A change of isotope requires its own phonon snapshot")
    if "epc_lab_frame" in inp and bool(inp["epc_lab_frame"]) != (w.epc.translation_basis is not None):
        raise ValueError("Translation frame mismatch for complex perturbation")
    ci, cf = (_quantum_axis_indices(inp.get(key, np.arange(w.size)), w.size, key)
              for key in ("epc_initial_bands", "epc_final_bands"))
    nm = 3*w.n if w.epc.modes is None else w.epc.modes.shape[1]
    shape = (len(k), len(q), len(cf), len(ci), nm)
    if (mask.shape != shape or raw.shape != shape or not mask.any() or
            not np.isfinite(raw[mask]).all() or np.any(raw[mask] < 0.)):
        raise ValueError("Use nonnegative intensities in eV² with the declared k/q/band/mode mask")
    if pair is not None:
        # This option is an explicit assertion of a common *reference*
        # electronic and phonon gauge. Only their cross trace is retained.
        short, total = (np.asarray(a) for a in pair)
        if any(a.shape != shape or not np.iscomplexobj(a) or not np.isfinite(a[mask]).all()
               for a in (short, total)):
            raise ValueError("A coherent pair needs matching complex short and total amplitudes in eV")
        main = short if record.epc_range == "short" else total
        if not np.allclose(abs(main[mask])**2, raw[mask], atol=1.e-13, rtol=1.e-6):
            raise ValueError("The paired amplitude is inconsistent with the vertex targets or units")
    active = np.flatnonzero(mask.any(axis=(0,2,3,4)))
    # Isolate the momentum grid from the immutable feature snapshot.
    local = copy.copy(w)
    local.row = replace(w.row, k=k)
    attr = {}
    if w.epc.modes is not None:
        if not np.array_equal(q, w.epc.q):
            raise ValueError("Precomputed modes must match the observed q grid")
        attr = dict(modes=w.epc.modes[active], frequencies=w.epc.frequencies[active])
    local.epc = replace(w.epc, band=local.row, q=q[active], **attr)
    gi, gf, gm = (inp.get(key) for key in ("epc_initial_groups","epc_final_groups","epc_mode_groups"))
    if 96*len(cf)*len(ci)*nm*chart.rank+96*len(chart.source)*chart.rank*len(ci) > workspace:
        raise MemoryError("One EPC tangent exceeds workspace_mib. Use a smaller measured band window.")
    for tile in local.couplings(mode_chunk=nm, q_chunk=q_chunk, amplitudes=True, _response_frame=True):
        j = active[tile["q_index"]]
        vectors, final, modes = tile["_response_frame"]
        freq = tile["phonon_freq_mev"]
        mg, _ = _epc_trace_axis(freq, np.arange(nm), None if gm is None else gm[j], 1.e-4)
        for ix, point in enumerate(tile["k_points"]):
            i = tile["k_start"]+ix
            valid = mask[i,j].transpose(2,0,1)
            if not valid.any():
                continue
            ig, iv = _epc_trace_axis(tile["incoming_ev"][ix], ci, None if gi is None else gi[i], 1.e-4)
            fg, fv = _epc_trace_axis(tile["outgoing_ev"][ix], cf, None if gf is None else gf[i,j], 1.e-4)
            block = (mg[:,None,None]*len(cf)+fg[None,:,None])*len(ci)+ig[None,None,:]
            available = valid & (freq[:,None,None] > min_mev) & fv[None,:,None] & iv[None,None,:]
            count = np.bincount(block.ravel())
            complete = np.bincount(block[available], minlength=len(count)) == count
            observed = available & complete[block]
            if not observed.any():
                continue
            keep = observed.any(axis=(1,2))
            incident = chart.incident(point, vectors[ix][:,ci])
            jac = chart.directions(incident, final[ix][:,cf], q[j], modes[keep], freq[keep]*.001)
            jac = jac[observed[keep]]
            def take(src):
                return src[cf][:,ci].transpose(2,0,1)[observed]
            sr = take(tile["g_short_mnnu_ev"][ix])
            combined = take(tile["g_mnnu_ev"][ix])
            long = combined-sr
            target = raw[i,j].transpose(2,0,1)[observed]
            measured = sr if record.epc_range == "short" else combined
            interference = None
            if pair is not None:
                sy = short[i,j].transpose(2,0,1)[observed]
                ly = total[i,j].transpose(2,0,1)[observed]-sy
                interference = sr, long, sy, ly
            ids = np.unique(block[observed], return_inverse=True)[1].ravel()
            yield jac, ids, measured, target, interference


def _epc_trace_factors(tiles, phase, xp, like):
    """RMS blocks and the complex cross trace of two coherent DFPT vertices.

    All amplitudes inside the fit are in meV. For matrices in independent
    incoming/outgoing/mode gauges, <long,short> is invariant under rotations
    of any of the three *whole* subspaces. Comparing phases entry by entry
    would instead be basis dependent, even for an isolated band.
    """
    groups, col, start = [], [], 0
    for jac, ids, value, target, pair in tiles:
        count = np.bincount(ids)
        groups.append(ids+start)
        start += len(count)
        col.append((value, target))
    ix = np.concatenate(groups)
    count = np.bincount(ix)
    z, y = (np.concatenate(a) for a in zip(*col))
    n = len(z)
    def avg(x):
        return np.bincount(ix, weights=x)/count
    def array(x):
        return _barray(x, like, xp)
    def components(v):
        return array(np.stack((v.real, v.imag), axis=-1))
    cross = None
    if phase and tiles[0][-1] is not None:
        s, l, ref, tail = (np.concatenate(a)*1000. for a in zip(*(tile[-1] for tile in tiles)))
        def cross_trace(long, short):
            v = long.conj()*short
            scale = np.sqrt(1.+avg(np.abs(long)**2))
            return (avg(v.real)+1j*avg(v.imag))/scale
        residual = cross_trace(l, s)-cross_trace(tail, ref)
        unit = l/np.sqrt(1.+avg(np.abs(l)**2))[ix]
        cross = components(residual), components(unit)
    return (_bindex(ix, like, xp), array(count), components(z*1000.), array(np.sqrt(avg(y)*1.e6+.01)),
            n, cross)


def _epc_trace_objective(factors, change, phase, xp):
    ix, counts, base, target, n, cross = factors
    def average(x):
        summed = _bscatter(x, ix, len(counts), xp)
        return summed/(counts if x.ndim == 1 else counts[:, None])
    def robust(squared):
        return squared/(xp.sqrt(1.+squared/16.)+1.)
    z = base+change
    diff = xp.sqrt(average(_bsum(z*z, -1, xp))+.01)-target
    value = robust(diff*diff)
    if cross is not None:
        start, u = cross
        dot = _bsum(u*change, -1, xp)
        skew = u[:,0]*change[:,1]-u[:,1]*change[:,0]
        residual = start+average(_bstack((dot, skew), -1, xp))
        value = value+phase*robust(_bsum(residual*residual, -1, xp))
    return xp.sum(value*counts)/n


class _FrozenVertexFit:
    """A disposable response fit. Any error before accept leaves the model unchanged."""
    def __init__(self, w, records, pairs, weights, phase, q_chunk, min_mev, workspace):
        self.phase, self.weights, self.w = float(phase), tuple(map(float, weights)), w
        self.chart = chart = _EPCStretchChart(w, workspace)
        self.xp = w.xp
        r, used = chart.rank, 96*chart.rank**2
        self.design, self.factors, self.coverage = [], [], []
        gram = np.zeros((r,r))
        for rec, pair, weight in zip(records, pairs, weights):
            tiles, length = [], 0
            for entry in _epc_training_tiles(w, chart, rec, pair, q_chunk, min_mev, workspace):
                used += 3*entry[0].nbytes
                if used > workspace:
                    raise MemoryError("Measured EPC chart exceeds workspace_mib. Select fewer k/q observations.")
                length += len(entry[0])
                tiles.append(entry)
            if not length:
                raise ValueError("No complete, positive-frequency observed multiplets in a calibration record")
            factors = _epc_trace_factors(tiles, phase, w.xp, w.h)
            self.factors.append(factors)
            observed = int(np.count_nonzero(rec.targets["epc_g_mev"][1]))
            self.coverage.append(dict(observed=observed, fitted=length, excluded=observed-length,
                                      traces=len(factors[1]), coherent=factors[-1] is not None,
                                      label_range=rec.epc_range))
            matrix = np.empty((2*length,r), dtype=float)
            start = 0
            for derivative, *_ in tiles:
                end = start+2*len(derivative)
                matrix[start:end:2] = derivative.real*1000.
                matrix[start+1:end:2] = derivative.imag*1000.
                start = end
            tiles.clear()
            gram += (matrix.T@matrix)*(weight/length)
            self.design.append(matrix)
        del entry, derivative, matrix
        values, vectors = np.linalg.eigh(gram)
        keep = values > max(1.e-12, 1.e-11*values[-1])
        if not keep.any():
            raise ValueError("No identifiable response directions in the chosen transitions")
        self.transform = vectors[:,keep]/np.sqrt(values[keep]+.01)
        self.basis = _barray(self.transform, w.h, w.xp)
        for i, matrix in enumerate(self.design):
            self.design[i] = _barray(matrix@self.transform, w.h, w.xp)
        if w.xp is not torch:
            mx.eval(self.basis, *self.design)

    def objective(self, x, ridge):
        value = 0.
        for a, factors, weight in zip(self.design, self.factors, self.weights):
            change = (a@x).reshape(-1,2)
            value = value+weight*_epc_trace_objective(factors, change, self.phase, self.xp)
        return value+.5*ridge*self.xp.sum((self.basis@x)**2)

    def solve(self, steps, ridge):
        from scipy.optimize import minimize
        xp, w = self.xp, self.w
        ridge = float(ridge)
        start = np.zeros(self.transform.shape[1])
        native = mx.value_and_grad(lambda z:self.objective(z, ridge)) if xp is not torch else None
        best, selected, initial, evaluations = math.inf, start, None, 0
        def closure(point):
            nonlocal best, selected, initial, evaluations
            value = _barray(point, w.h, xp)
            if xp is torch:
                with torch.enable_grad():
                    value.requires_grad_(True)
                    loss = self.objective(value, ridge)
                    grad, = torch.autograd.grad(loss, value)
            else:
                loss, grad = native(value)
                mx.eval(loss, grad)
            y, g = float(loss.item()), _mlx_numpy_of(grad)
            if not np.isfinite(g).all() or not math.isfinite(y):
                raise FloatingPointError("Nonfinite EPC fit or adjoint. Model unchanged.")
            if initial is None:
                initial = y
            if y < best:
                best, selected = y, point.copy()
            evaluations += 1
            return y, g.copy()
        result = minimize(closure, start, jac=True, method="L-BFGS-B",
                          options=dict(maxiter=steps, maxcor=18, ftol=1.e-11))
        chosen = self.transform@selected
        return chosen, dict(before=initial, after=best, evaluations=evaluations,
                            solver_status=str(result.message), rank=len(selected),
                            active_columns=self.chart.rank, update_norm=float(np.linalg.norm(chosen)),
                            coverage=self.coverage)

    def accept(self, chosen, report):
        self.w._current_snapshot()
        head = self.w.model.socket_modules["epc_socket"]
        change = self.chart.lift(chosen, head)
        report["updated"] = report["after"] < report["before"]
        if report["updated"]:
            with torch.no_grad():
                candidate = {name:getattr(head, name)+inc for name,inc in change.items()}
                if not all(torch.isfinite(p).all() for p in candidate.values()):
                    raise FloatingPointError("Nonfinite vertex correction. Model unchanged.")
                for name, parameter in candidate.items():
                    getattr(head, name).copy_(parameter)
        return report


def refine_epc_readout(window, records=None, *, weights=None, coherent_pairs=None,
                       phase_weight=1., ridge=.05, steps=120, q_chunk=8, min_mev=0., workspace_mib=384):
    """Optional fixed-geometry DFPT refinement, before creating the next optimizer.

    Use an eval-mode FP64 orthogonal QuantumWindowEngine(epc=True) and
    training records on the *same crystal*, basis, Born and mode conventions.
    The default is the window batch's record. An optional entry in coherent_pairs
    is (short, total) in eV in the exact same reference gauge, [k,q,f,i,mode].
    Use None for independent calculations. No measured phase enters inference.
    Weights apply to mean errors per record. Return a coverage audit including
    clipped multiplets and nonpositive modes. Rebuild the window after updating.
    The response-only preconditioner runs once on CPU. All contractions of the
    fitted response with the loss use the snapshot's native autodiff engine.
    """
    if records is None:
        records = _quantum_records(window.batch)
    records = tuple(records)
    pairs = (None,)*len(records) if coherent_pairs is None else tuple(coherent_pairs)
    weights = np.asarray(np.ones(len(records)) if weights is None else weights, dtype=float)
    if (not records or len(pairs) != len(records) or weights.shape != (len(records),)
            or not np.isfinite(weights).all() or np.any(weights <= 0.)):
        raise ValueError("Provide one positive fit weight and optional coherent pair per training record")
    if any(not math.isfinite(x) or x < 0 for x in (min_mev, phase_weight, ridge, workspace_mib)):
        raise ValueError("Use finite nonnegative response controls")
    for count in (q_chunk, steps):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError("q_chunk and steps must be positive integers")
    with window._scope():
        fit = _FrozenVertexFit(window, records, pairs, weights, phase_weight, q_chunk,
                               min_mev, int(workspace_mib*2**20))
        change, report = fit.solve(steps, ridge)
    return fit.accept(change, report)


def _fixed_band_objective(model, batch, backend, *, linear_map=False):
    """One immutable feature snapshot, streamed through the native orbital and eigenvalue kernels."""
    head = model.socket_modules["band_hamiltonian"]
    b = batch.clone()
    record = _quantum_records(b)[0]
    ref, bits = record.targets["band_eigenvalues_ev"]
    request = dict(epc=False, k_chunk=1, capture_readout=True)
    b._band_snapshot = request
    with compute_engine_scope(backend), torch.no_grad():
        model(b, training=False, compute_forces=False, compute_polarizability=False,
              compute_dipole=False, compute_effective_field=False)
    row = request["row"]
    features, edge, basis, basis3, moments = request["coefficients"]
    xp = torch if backend == "torch" else mx
    if xp is torch:
        features, edge = ({k:v.detach() for k,v in fields.items() if torch.is_tensor(v)}
                          for fields in (features, edge))
        if moments is not None:
            moments = moments.detach()
    like = features["s"]
    columns = record.inputs.get("band_indices")
    width = len(b.positions)*sum(2*l+1 for l in head.shells)*(2 if head.soc else 1)
    if ref.shape != (len(row.k), width if columns is None else len(columns)) or bits.shape != ref.shape:
        raise ValueError("Band refinement requires the measured k grid and its exact column mapping")
    if columns is not None:
        columns = _bindex(columns, like, xp)
    values = _barray(np.where(bits, ref, 0.), like, xp)
    mask = _barray(bits, like, xp) > 0.
    balance = _band_edge_balance(bits)
    density = _band_resolvent_measure(ref, bits, record.inputs)
    if density is not None:
        density = _barray(density, like, xp)
    changes = _band_change_plan(record.inputs.get("k_points"), bits, b.cell, b.pbc, like, xp)
    mu = _band_fermi_reference(record)
    gaps = []
    for key in ("band_gap_ev", "band_direct_gap_ev"):
        if key in record.targets and record.targets[key][1].any():
            if not row.occupied:
                raise ValueError("A band gap label requires an occupied subspace")
            gaps.append((key, float(record.targets[key][0].item())))
    scales = VALIDATION_MAE_SCALES

    compact_sites = linear_map and features.get("site_z") is not None
    if compact_sites:
        elements, inverse = np.unique(_mlx_numpy_of(features["site_z"]).reshape(-1), return_inverse=True)
        reduced = dict(features, site_z=_bindex(inverse, like, xp), bond_z=features["site_z"])

    def assemble(p):
        # The reconstruction check still evaluates the original full
        # species table, including the actual atom-number indexing.
        small = compact_sites and len(elements) < 119 and p["species_energy"].shape[0] == len(elements)
        h0, he, s0, se = _band_real_blocks(p, reduced if small else features, edge, basis, basis3, head.shells,
                                          head.soc, head.orthogonal, moments, xp, radius=head.radius)
        h = _bloch_blocks(_bcat((h0, he), 0, xp), row, row.k, xp)
        s = None
        if not row.orthogonal:
            overlap = _bcat((s0, se*_band_overlap_scale(se, row, xp)), 0, xp)
            s = _bloch_blocks(overlap, row, row.k, xp)
        return h, s

    def spectral(h, s=None):
        if xp is torch:
            e, _ = _band_eigh(h, s, xp)
        else:
            # The fixed-feature objective has no eigenvector or projector
            # targets. Avoid gauge recovery and its O(n) MLX dispatches.
            e = (_mlx_orthogonal_trace(h) if s is None else _mlx_band_trace(h, s))[0]
        predicted = e if columns is None else e[:, columns]
        delta = xp.where(mask, predicted-values, xp.zeros_like(values))/scales["band_eigenvalues_ev"]
        loss = _band_spectral_distance(delta, mask, xp) + .5*_band_centered_term(delta, mask, xp)
        loss = loss + _band_dispersion_alignment(predicted, values, mask, scales["band_eigenvalues_ev"], xp)
        loss = loss + _frontier_shape(delta, mask, record.inputs, xp)
        loss = loss + _band_change_term(delta, changes, xp)
        if density is not None:
            loss = loss + _band_resolvent_term(delta, density, xp)
        if gaps:
            v, c = e[:, row.occupied-1], e[:, row.occupied]
            if mu is not None:
                loss = loss + _band_fermi_penalty(_bmax(v, 0, xp), _bmin(c, 0, xp),
                                                   mu, scales["band_eigenvalues_ev"], xp)
            for name, target in gaps:
                if name == "band_direct_gap_ev":
                    gap = _bmin(c-v, 0, xp)
                else:
                    gap = _bmin(c, 0, xp)-_bmax(v, 0, xp)
                    if target <= 0.:
                        gap = xp.where(gap > 0., gap, xp.zeros_like(gap))
                loss = loss + balance*_huber_elements((gap-target)/scales[name], .5, xp)
        return loss
    if linear_map:
        if not row.orthogonal:
            raise ValueError("The Hamiltonian chart requires an orthogonal basis")
        def hamiltonian(p):
            return assemble(p)[0]
        if compact_sites:
            hamiltonian.site_rows = elements
        return hamiltonian, spectral
    return lambda p: spectral(*assemble(p))


def _band_calibration_snapshot(model,batch,backend):
    """Freeze the shared features for one pass over the observed training rows."""
    b = batch.clone()
    request = dict(epc=False,k_chunk=1,capture_readout=True,capture_layout=True)
    b._band_snapshot = request
    with compute_engine_scope(backend),torch.no_grad():
        model(b,training=False,compute_forces=False,compute_polarizability=False,
              compute_dipole=False,compute_bec=False,compute_effective_field=False)
    nodes,edge,basis,basis3,spin = request["coefficients"]
    if backend=="torch":
        nodes,edge = ({k:v.detach() for k,v in d.items() if torch.is_tensor(v)} for d in (nodes,edge))
        if spin is not None:
            spin = spin.detach()
    return nodes,edge,basis,basis3,spin,request["rows"]


def _band_calibration_map(model,batch,backend,signed,stars,workspace,sector=None):
    """Return a matrix-free linear operator from readout parameters to H.

    Always keep real-space signs and radial copies. A separate spectral
    functional consumes a Hermitian map, never labelled eigenvectors.
    """
    head = model.socket_modules["band_hamiltonian"]
    xp = torch if backend=="torch" else mx
    params = {k:v.detach() if xp is torch else _mlx_to_mx(v.detach()) for k,v in head.named_parameters()}
    active = [k for k,v in head.named_parameters() if v.requires_grad]
    if not active:
        raise ValueError("No active band readout parameters")
    lengths = [int(math.prod(params[k].shape)) for k in active]
    split = np.cumsum(lengths)[:-1].tolist()
    start = _bcat([params[k].reshape(-1) for k in active],0,xp)
    op = _ArrayOps(xp,start)
    def unpack(v):
        parts = v.split(lengths) if xp is torch else mx.split(v,split)
        return {k:w.reshape(params[k].shape) for k,w in zip(active,parts)}
    width = sum(2*l+1 for l in head.shells)*(2 if head.soc else 1)
    records = _quantum_records(batch)
    if not records or len(records)!=len(batch.ptr)-1:
        raise ValueError("Supply one electronic training record per graph")
    if not signed:
        # Bound the full (uncompressed) reconstruction as well as the solve.
        memory = sum(16*width**2*(int(b-a)**2)*len(r.inputs.get("k_points", ()))
                     for a,b,r in zip(batch.ptr,batch.ptr[1:],records))
        if memory*6 > workspace:
            raise MemoryError("Band fit exceeds the k-space budget. Use fewer training rows or increase workspace_mib.")
    features,edges,F,G,spin,rows = _band_calibration_snapshot(model,batch,backend)
    r = edges["edge_r"]
    live = 8*len(r)*(12*width**2+16*int(model.cfg.num_channels))
    if live>workspace:
        raise MemoryError("The chosen orbital block batch exceeds workspace_mib")
    if hasattr(head,"multicentre") and len(r):
        radial = _bond_radial_basis(r,head.radius,head.radial.shape[0],xp)
        features = dict(features,band_environment_design=_multicentre_design(features,edges,head.shells,radial,xp))
    if hasattr(head,"site_triangle"):
        fields = _site_triangle_channels(features["band_multipoles"][:len(features["s"])],head.shells,xp)
        features = dict(features,site_triangle=fields)
    def blocks(v):
        return _band_real_blocks({**params,**unpack(v)},features,edges,F,G,
                head.shells,head.soc,True,spin,xp,radius=head.radius)
    info = dict(structures=len(rows),observations=0,matrices=0,sampled_k=0)
    if signed:
        indices,truth = [],[]
        keys = {"band_block_index":_band_block_index(rows,torch.device("cpu"))}
        for g,(row,record) in enumerate(zip(rows,records)):
            name = "hamiltonian_realspace_ev"
            if name not in record.targets:
                raise ValueError("Every signed training row needs H(i,j,R)")
            y,mask = record.targets[name]
            mask = np.asarray(mask,bool)
            take = _quantum_block_rows(keys,batch,g,record,name).numpy()
            if y.shape!=(len(take),width,width,2) or mask.shape!=y.shape:
                raise ValueError("The signed H observation must match the full local spin-orbital basis")
            if not mask.any() or not np.isfinite(y[mask]).all():
                raise ValueError("Missing or non-finite signed Hamiltonian")
            if not head.soc and np.any(np.abs(y[...,1][mask[...,1]])>1.e-10):
                raise ValueError("A real spinless readout cannot regress a complex hopping gauge")
            if not head.soc:
                mask = mask.copy()
                mask[...,1] = False
                if not mask.any():
                    raise ValueError("No observed real-space coefficients for a spinless fit")
            item = np.flatnonzero(mask)
            indices.append((take[:,None]*(2*width**2)+np.arange(2*width**2)).ravel()[item])
            truth.append(np.asarray(y).ravel()[item])
        keep = op.index(np.concatenate(indices))
        target = op.const(np.concatenate(truth))
        info.update(observations=len(target),matrices=len(features["s"])+len(r))
        if sector is not None:
            sector.update(tokens=(features,edges,F,G),indices=np.concatenate(indices),head=head)
        def assemble(v):
            return op.concat(blocks(v)[:2],0).reshape(-1)[keep]
        return start,unpack,assemble,None,target,info
    packs,groups = [],{}
    for i,(row,record) in enumerate(zip(rows,records)):
        if "band_eigenvalues_ev" not in record.targets or "_k_inclusion_weight" in record.inputs:
            raise ValueError("Supply unthinned observed energies for every training row")
        if "k_points" not in record.inputs or not np.array_equal(record.inputs["k_points"],row.k):
            raise ValueError("Refinement needs the k points belonging to the observed levels")
        y,mask = record.targets["band_eigenvalues_ev"]
        mask = np.asarray(mask,bool)
        n = row.nodes.stop-row.nodes.start
        size = _physical_bands(row,width*n)
        cols = np.asarray(record.inputs.get("band_indices",np.arange(size)))
        if y.shape!=(len(row.k),len(cols)) or mask.shape!=y.shape or not mask.any() or not np.isfinite(y[mask]).all():
            raise ValueError("Incomplete mapping of observed levels onto the orbital frame")
        labels = np.zeros((len(row.k),size))
        measure = np.zeros_like(labels)
        labels[:,cols] = np.where(mask,y,0.)
        w = np.asarray(record.inputs.get("k_weights",np.ones(len(row.k))),float).reshape(-1)
        if not np.isfinite(w).all() or (w<0.).any() or len(w)!=len(row.k):
            raise ValueError("Invalid reciprocal sampling weights")
        measure[:,cols] = mask*w[:,None]
        if measure.sum()<=0.:
            raise ValueError("No active k weights in the observed subspace")
        measure /= measure.sum()*len(rows)
        orbit = None
        if stars and len(row.k)>1 and spin is None and _band_support(row) is None:
            orbit = _geometric_q_orbits(row.k,_mlx_numpy_of(batch.cell.reshape(-1,3,3)[i]),
                    _mlx_numpy_of(batch.pbc.reshape(-1,3)[i]),_mlx_numpy_of(batch.positions[row.nodes]),
                    _mlx_numpy_of(batch.atomic_numbers[row.nodes]),tolerance=1.e-10)
        if orbit is None:
            orbit = np.arange(len(row.k))
        _,ids,inverse = np.unique(orbit,return_index=True,return_inverse=True)
        inverse = inverse.reshape(-1)
        # Keep the full observation grid for the robust nonlinear loss.
        # Approximate symmetry of the label cannot merge two observations.
        first = sum(len(t[0]) for t in groups.get(size,()))
        groups.setdefault(size,[]).append((ids,inverse+first,labels,measure,len(packs)))
        mass = np.bincount(inverse,weights=measure.sum(1),minlength=len(ids))/size
        phase = _band_phase(row.k[ids],row.offset,start,xp)
        packs.append((row,phase,op.const(np.sqrt(mass))))
        info["observations"] += int(mask.sum())
        info["matrices"] += len(ids)
        info["sampled_k"] += len(row.k)
    measures,offsets = [],[]
    for size,items in groups.items():
        expand = op.index(np.concatenate([a[1] for a in items]))
        target = op.const(np.concatenate([a[2] for a in items]))
        measure = op.const(np.concatenate([a[3] for a in items]))
        members = [a[-1] for a in items]
        count = sum(len(a[0]) for a in items)
        mass = op.concat([packs[j][2] for j in members],0)
        measures.append((members,size,expand,target,measure,mass))
        offsets.append(2*size**2*count)

    def assemble(v):
        images,_ = _band_partition(*blocks(v),rows,xp)
        pieces = []
        for (row,phase,_),(h,_,u,_) in zip(packs,images):
            pieces.append(_bloch_blocks(op.concat((u,h),0),row,None,xp,phase=phase))
        return op.concat([op.concat([pieces[j] for j in q[0]],0).reshape(-1) for q in measures],0)
    def spectral(flat,width_ev):
        value = 0.
        offset = 0
        for count,(_,size,expand,target,measure,_) in zip(offsets,measures):
            hk = flat[offset:offset+count].reshape(-1,size,size,2)
            e = _band_eigh(hk,None,torch)[0] if xp is torch else _mlx_orthogonal_trace(hk)[0]
            diff = e[expand]-target
            residual = diff*diff
            # Pseudo-Huber in eV. Keep the quadratic limit well-conditioned.
            value = value+xp.sum(measure*residual/(xp.sqrt(residual+width_ev**2)+width_ev))
            offset += count
        return value
    metric = op.concat([(mass[:,None]*op.const(np.ones((1,2*size*size)))).reshape(-1)
                         for _,size,_,_,_,mass in measures],0)
    return start,unpack,assemble,spectral,metric,info
