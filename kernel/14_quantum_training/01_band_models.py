

# Periodic-table blocks, independent of the descriptor backend and of
# the ordering of the model's chemical element table. No fitted values.
@functools.lru_cache(maxsize=120)
def _orbital_block(z):
    """Neutral-atom shell prior for the first search direction only.

    Order the complete multiplets by (n+l,n). This does not assign an
    oxidation state, a valence, or replace the measured occupation. An
    open f manifold is not evidence for any of the available s/p/d trials.
    """
    left = int(z)
    if 1 <= left <= 118:
        for _, _, l in sorted((n+l, n, l) for n in range(1, 8) for l in range(n)):
            left -= 2*(2*l+1)
            if left <= 0:
                return "spd"[l] if l < 3 else ""
    return ""


def _band_ligand_trial(head, batch, contacts, r0):
    """Resolve the local d-shell ordering before fitting its dispersion.

    A partially occupied degenerate level has no invariant gradient of its
    internal splitting. Project the axial d-sigma ligand repulsion onto
    the L=4 crystal-field channel. Choose the scale for each observed
    central species from the coordination of its isolated multiplets. A
    symmetry-protected contact is never resolved by picking a cartesian axis.
    """
    if not contacts or 2 not in head.shells or not head.ligand_field.requires_grad:
        return False
    shells = head.shells
    n = sum(2*l+1 for l in shells)
    first = sum(2*l+1 for l in shells[:shells.index(2)])
    axes = _band_ligand_axes(shells)
    offset = len(axes[2][0]) + axes[4][0].index(2)
    proj = axes[4][1][0].reshape(9, n, n)[:, first:first+5, first:first+5]
    tensor = _orbital_harmonics()[4].reshape(9, 81)
    z = _mlx_numpy_of(batch.atomic_numbers).reshape(-1)
    src, dst = _mlx_numpy_of(batch.edge_index)
    if not len(src):
        return False
    xyz = np.asarray(_mlx_numpy_of(batch.positions), float)
    vec = xyz[dst]+_mlx_numpy_of(batch.shifts)-xyz[src]
    dist = np.linalg.norm(vec, axis=1)
    selected = np.zeros(len(xyz), dtype=bool)
    for sites, *_ in contacts:
        selected[sites] = True
    active = selected[src] & (dist > 1.e-6) & (dist < head.radius)
    if not np.any(active):
        return False
    k = head.radial.shape[0]
    x = np.linspace(0., head.radius, k)/r0
    envelope = np.minimum(1.75, 1.09/(x*x+.09))**2.5*np.exp(-11.*np.maximum(x-1.,0.)**2)
    sums = np.zeros((len(xyz), 9))
    # Bound the temporary Cartesian fourth power even for large cells.
    indices = np.flatnonzero(active)
    for start in range(0, len(indices), 4096):
        ii = indices[start:start+4096]
        radial = _bond_radial_basis(torch.from_numpy(dist[ii]), head.radius, k, torch).numpy() @ envelope
        u = vec[ii]/dist[ii, None]
        power = (u[:, :, None]*u[:, None, :]).reshape(-1, 9)
        y = (power[:, :, None]*power[:, None, :]).reshape(-1, 81) @ tensor.T
        np.add.at(sums, src[ii], radial[:, None]*y)
    levels = np.linalg.eigvalsh(np.einsum("am,mij->aij", sums, proj))
    by_site = {}
    for sites, filled, splitting, span in contacts:
        trial = np.sort(levels[sites].ravel())
        if not 0 < filled < len(trial):
            continue
        width = np.ptp(trial)
        step = trial[filled]-trial[filled-1]
        if step > max(1.e-5, .05*width):
            for number in np.unique(z[sites]):
                by_site.setdefault(int(number), []).append(min(splitting/step, span/width))
    # The scalar and L=2 terms start at zero. Do not infer an axial order
    # from a splitting alone. The L=4 block has a fixed gain of 1/4.
    for number, values in by_site.items():
        trial = 4.*np.median(values)*envelope
        head.ligand_field[number, :, offset].copy_(head.ligand_field.new_tensor(trial))
    return bool(by_site)


def _band_isolated_manifold(head, records, batch, width, *, contacts=None):
    """Recognize a resolved ligand p manifold below a partly filled d shell.

    A complete d multiplet, the p upper edge, the spin count and a *global*
    separation on the supervised k path must agree. Do not discard semicore
    bands or renumber occupations. In particular, a hybridized p-d valence
    complex without an intervening spectral gap uses the ordinary trial.
    """
    if (batch is None or getattr(batch, "atomic_numbers", None) is None or
            head.shells[:3] != (0, 1, 2) or not head.species_energy.requires_grad):
        return False
    ptr = batch.ptr.detach().cpu().tolist()
    numbers = batch.atomic_numbers.reshape(-1).detach().cpu().numpy()
    spin = 2 if head.soc else 1
    blocks, shifts = [], {}
    for i, rec in enumerate(records):
        obs = rec.targets.get("band_eigenvalues_ev")
        if obs is None or not obs[1].any():
            continue
        z = numbers[ptr[i]:ptr[i+1]]
        roles = {int(a): _orbital_block(a) for a in np.unique(z)}
        if set(roles.values()) != {"d", "p"}:
            return False
        nd = sum(roles[a] == "d" for a in z)*spin
        np_ = len(z)*spin-nd
        occ = int(rec.inputs.get("n_occupied", 0))
        data, valid = obs
        ids = np.asarray(rec.inputs.get("band_indices", np.arange(data.shape[-1])))
        # Allow an explicit closed s+p semicore on the d sites, or an
        # effective-valence basis with these four orbitals left empty.
        choices = []
        for core in (True, False):
            start = 4*(np_ + (nd if core else 0))
            end = start+5*nd
            if not start < occ < end:
                continue
            dcols = np.flatnonzero((ids >= start) & (ids < end))
            pcols = np.flatnonzero((ids >= start-3*np_) & (ids < start))
            if (not np.array_equal(np.sort(ids[dcols]), np.arange(start, end)) or
                    len(pcols) < spin or start-1 not in ids[pcols] or
                    not valid[:, dcols].all() or not valid[:, pcols].all()):
                continue
            p, d = data[:, pcols], data[:, dcols]
            if d.min()-p.max() > .25*width:
                choices.append((core, p.mean(), d.mean(), p.min(), d.max()))
        if len(choices) != 1:
            return False
        core, p, d, lo, hi = choices[0]
        blocks.append((roles, core, p, d, lo, hi))
        if contacts is not None and occ % spin == 0:
            start = 4*(np_ + (nd if core else 0))
            cols = np.flatnonzero((ids >= start) & (ids < start+5*nd))
            bands = data[:,cols[np.argsort(ids[cols])]]
            filled = occ-start
            gap = bands[:,filled].min()-bands[:,filled-1].max()
            if gap > 0.:
                sites = ptr[i]+np.flatnonzero([roles[a] == "d" for a in z])
                # Geometric mean limits the bias from using vertical
                # transitions to initialize the local energy splitting.
                splitting = math.sqrt(gap * np.median(bands[:, filled]-bands[:, filled-1]))
                contacts.append((sites, filled//spin, splitting, np.ptp(bands)))
    if not blocks or len({c for _, c, *_ in blocks}) != 1:
        return False
    low = min(b[4] for b in blocks)-1.25*width
    high = max(b[5] for b in blocks)+.55*width
    for roles, core, p, d, _, _ in blocks:
        for a, kind in roles.items():
            trial = np.full(len(head.shells), high)
            if kind == "d":
                if core:
                    trial[:2] = low
                trial[2] = d
            else:
                trial[0], trial[1] = low, p
            shifts.setdefault(a, []).append(trial)
    atoms = sorted(shifts)
    levels = np.stack([np.mean(shifts[a], axis=0) for a in atoms])
    head.species_energy[atoms] = head.species_energy.new_tensor(levels)-head.shell_energy
    return True


def _band_shell_trial(head, records, batch, width, filling):
    """Initialize relative shell centres in the isolated-ion limit, if identifiable.

    No reference eigenvectors are required. A filled ligand s+p manifold
    and an open d manifold have different atomic limits. With a partial
    window or an ambiguous electron count, never infer the energy of a
    missing band. All offsets start at zero and remain fully trainable.
    """
    if (batch is None or getattr(batch, "atomic_numbers", None) is None or
            head.shells[:2] != (0, 1) or not head.species_energy.requires_grad):
        return 1.
    ptr = batch.ptr.detach().cpu().tolist()
    zs = batch.atomic_numbers.reshape(-1).detach().cpu().numpy()
    shifts, hopping = {}, []
    spin = 2 if head.soc else 1
    levels = head.shell_energy.detach().cpu().numpy()
    for i, rec in enumerate(records):
        obs = rec.targets.get("band_eigenvalues_ev")
        occ = int(rec.inputs.get("n_occupied", 0))
        if obs is None or not occ or not obs[1].any():
            continue
        z = zs[ptr[i]:ptr[i+1]]
        species = {int(a): _orbital_block(a) for a in np.unique(z)}
        kinds = set(species.values())
        amp = 1.
        if kinds == {"d", "p"} and 2 in head.shells and filling > 2.5:
            # Leave room for the d-shell crystal field near the active
            # bands. Starting the ligand d shell there traps flat states.
            for a, kind in species.items():
                delta = np.zeros_like(levels)
                delta[1] = -.5*width
                if kind == "d":
                    delta[0] = 1.5*width
                    delta[head.shells.index(2)] = .25*width
                else:
                    delta[head.shells.index(2)] = 1.5*width
                shifts.setdefault(a, []).append(delta)
        elif kinds == {"s", "p"}:
            data, mask = obs
            ns = sum(species[a] == "s" for a in z)*spin
            np_ = len(z)*spin-ns
            stop = 4*(np_+ns)
            ids = np.asarray(rec.inputs.get("band_indices", np.arange(data.shape[-1])))
            if occ != 4*np_ or len(ids) < stop or not np.array_equal(ids[:stop], np.arange(stop)):
                continue
            if not mask[:, :stop].any(axis=0).all():
                continue
            means = np.where(mask[:, :stop], data[:, :stop], 0.).sum(0)/mask[:, :stop].sum(0)
            if means[occ] <= means[occ-1]:
                continue
            for a, kind in species.items():
                j, count = (0, np_) if kind == "p" else (occ, ns)
                delta = np.zeros_like(levels)
                delta[0] = means[j:j+count].mean()-levels[0]
                delta[1] = means[j+count:j+4*count].mean()-levels[1]
                shifts.setdefault(a, []).append(delta)
            amp = .35
        hopping.append(amp)
    if shifts:
        ids = sorted(shifts)
        offsets = np.stack([np.median(shifts[a], axis=0) for a in ids])
        head.species_energy[ids] = head.species_energy.new_tensor(offsets)
    return float(np.median(hopping)) if hopping else 1.


def _band_elemental_trial(head, records, batch):
    """Resolve different atomic manifolds in a heterogeneous first batch.

    A median filling across p and d elements can leave every d hopping
    channel unseeded. Use spin-complete s+p or s+d windows independently.
    Only the direction out of the flat origin depends on these labels.
    """
    if (batch is None or getattr(batch, "atomic_numbers", None) is None or
            head.shells[:3] != (0, 1, 2) or not head.species_energy.requires_grad):
        return False
    ptr = batch.ptr.detach().cpu().tolist()
    atoms = batch.atomic_numbers.detach().reshape(-1).cpu().numpy()
    groups = {}
    for i, row in enumerate(records):
        obs = row.targets.get("band_eigenvalues_ev")
        if obs is None or not obs[1].any():
            continue
        z = np.unique(atoms[ptr[i]:ptr[i+1]])
        if len(z) != 1:
            return False
        a = int(z[0])
        kind = _orbital_block(a)
        sites = (ptr[i+1]-ptr[i])*(2 if head.soc else 1)
        limit = sites*{"p": 4, "d": 6}.get(kind, 0)
        values, valid = obs
        indices = np.asarray(row.inputs.get("band_indices", np.arange(values.shape[-1])))
        occ = int(row.inputs.get("n_occupied", 0))
        if (not sites <= occ < limit or values.shape[-1] != limit or
                not np.array_equal(indices, np.arange(limit)) or not valid.all()):
            return False
        levels = values.mean(axis=0)
        spread = float(values.std())
        if spread <= 1.e-6 or levels[-1] < levels[0]:
            return False
        centre = levels[sites:].mean()
        shifts = np.full(len(head.shells), levels[-1]+spread)
        if kind == "p":
            shifts[0], shifts[1] = levels[:sites].mean(), centre
        else:
            # The diffuse s level can cross the d complex. Never force
            # their order by assuming the lowest band is purely s.
            shifts[0], shifts[2] = centre-.5*spread, centre
        groups.setdefault(a, []).append(shifts)
    if len(groups) < 2:
        return False
    elements = sorted(groups)
    trial = np.stack([np.mean(groups[z], axis=0) for z in elements])
    head.species_energy[elements] = head.species_energy.new_tensor(trial)-head.shell_energy
    return True


def _band_sd_trial(head, records, batch, width):
    """Seed an s+d manifold separated in mean energy from an upper p triplet.

    A partial band window or a mixed ligand environment is insufficient
    evidence. This is an initial search direction for complete d-block
    spectra, not an occupation rule: an s/d crossing is allowed throughout.
    """
    if (head.shells[:3] != (0, 1, 2) or not head.shell_energy.requires_grad
            or batch is None or getattr(batch, "atomic_numbers", None) is None):
        return False
    numbers = batch.atomic_numbers.detach().reshape(-1).cpu().numpy()
    ptr = batch.ptr.detach().cpu().tolist()
    levels = []
    for i, record in enumerate(records):
        obs = record.targets.get("band_eigenvalues_ev")
        if obs is None or not obs[1].any():
            continue
        z = numbers[ptr[i]:ptr[i+1]]
        if not len(z) or any(_orbital_block(a) != "d" for a in np.unique(z)):
            return False
        ns = len(z)*(2 if head.soc else 1)
        values, mask = obs
        ids = np.asarray(record.inputs.get("band_indices", np.arange(values.shape[-1])))
        if (len(ids) < 9*ns or not np.array_equal(ids[:9*ns], np.arange(9*ns))
                or not mask[:, :9*ns].all()):
            return False
        # The observed dimensions of the lower and upper groups are 6:3
        # per spin and site. Do not assign p levels in an entangled window.
        means = values[:, :9*ns].mean(axis=0)
        sep = np.diff(means)
        if sep[6*ns-1] < .5*width or sep[6*ns-1] < sep.max():
            return False
        trial = [means[:ns].mean(), means[6*ns:].mean(), means[ns:6*ns].mean()]
        trial.extend([means[-1]+width]*(len(head.shells)-3))
        levels.append(trial)
    if not levels:
        return False
    head.shell_energy.copy_(head.shell_energy.new_tensor(np.median(levels, axis=0)))
    return True


def _band_extended_trial(head, records, batch, levels, centre, width):
    """Seed an observed conduction manifold beyond the s+p capacity.

    Eigenvalues alone do not identify orbitals. Use the upper centroid as
    an energy scale, not a constraint. Where the entire lower manifold at
    Gamma resolves into the expected numbers of singlets and triplets,
    shrink the s,p trial towards their traces. Never classify a spinor by
    a spinless multiplicity, or extrapolate across a hole in the window.
    """
    if batch is None or head.soc or head.shells[:3] != (0, 1, 2):
        return False
    ptr = batch.ptr.detach().cpu().tolist()
    upper, traces = [], []
    for i, rec in enumerate(records):
        obs = rec.targets.get("band_eigenvalues_ev")
        if obs is None or not obs[1].any():
            continue
        data, valid = obs
        n = ptr[i+1]-ptr[i]
        occ = int(rec.inputs.get("n_occupied", 0))
        ids = np.asarray(rec.inputs.get("band_indices", np.arange(data.shape[-1])))
        if (not n <= occ <= 2.5*n or len(ids) < 5*n or not np.array_equal(ids, np.arange(len(ids)))
                or not valid.any(axis=0).all()):
            return False
        hi = data[:, 4*n:]
        upper.append(float(hi[valid[:, 4*n:]].mean()))
        k = rec.inputs.get("k_points")
        if k is None:
            continue
        gamma = np.flatnonzero((np.abs(k-np.rint(k)) < 1.e-8).all(axis=1) & valid[:, :4*n].all(axis=1))
        if not len(gamma):
            continue
        e = data[gamma[0], :4*n]
        groups = np.split(e, np.flatnonzero(np.diff(e) > 1.e-3)+1)
        a, b = ([g.mean() for g in groups if len(g) == size] for size in (1, 3))
        if len(a) == len(b) == n:
            traces.append((np.mean(a), np.mean(b)))
    if not upper:
        return False
    # Lift the auxiliary s shell relative to d. A nonzero d-p trial below
    # removes the stationary flat branch even in perfect site symmetry.
    levels[2] = centre + width*float(np.clip((np.median(upper)-centre)/width, .6, 1.75))
    for i, l in enumerate(head.shells[3:], 3):
        levels[i] = levels[2]+(.5, .65, .95)[l]*width
    if len(traces) == len(upper):
        for i, value in enumerate(np.median(traces, axis=0)):
            levels[i] = .5*(levels[i]+float(value))
    return True


def _band_atomic_observation(z, record, shells, soc):
    """Training-only sufficient statistics for the zero-hopping limit.

    A subsampled window keeps its physical column indices. Missing columns
    carry no weight. No orbital character is assigned to an observed band.
    """
    item = record.targets.get("band_eigenvalues_ev")
    if item is None or not len(z):
        return None
    inp = record.inputs
    if "enable_soc" in inp and bool(inp["enable_soc"]) != bool(soc):
        return None
    e, mask = item
    ids = np.asarray(inp.get("band_indices", np.arange(e.shape[1])), int)
    if not len(ids) or not mask.any():
        return None
    kinds, mult = np.unique(np.asarray(z, int).reshape(-1), return_counts=True)
    if kinds.min() <= 0 or kinds.max() > 118:
        return None
    n = len(shells)
    keys = (kinds[:, None]*n+np.arange(n)).reshape(-1)
    multiplicity = (1+int(soc))*(2*np.asarray(shells)+1)
    deg = (mult[:, None]*multiplicity).reshape(-1)
    if ids.min() < 0 or ids.max() >= deg.sum():
        return None  # The training contract reports an incompatible orbital window.
    kw = inp.get("k_weights")
    w = mask.astype(float)
    if kw is not None:
        w *= np.asarray(kw, float).reshape(-1, 1)
    sums = w.sum(0)
    keep = sums > 0.
    if not keep.any():
        return None
    clean = np.where(mask[:, keep], e[:, keep], 0.)
    w = w[:, keep]/sums[keep]
    mean = (w*clean).sum(0)
    variance = (w*(clean-mean)**2).sum(0).mean()
    if not np.isfinite(mean).all() or not math.isfinite(variance):
        raise ValueError("Non-finite observed atomic-limit spectrum")
    idx = ids[keep]
    order = idx.argsort()
    mu = inp.get("fermi_ev")
    if mu is not None:
        mu = float(mu)
        if not math.isfinite(mu):
            raise ValueError("Non-finite chemical potential in band trial")
    return keys, deg, idx[order], mean[order], variance, mu


def _band_closed_subshell_trial(rows, elements, initial, reference, scale, shells):
    """A second atomic-limit ordering for occupied inner d multiplets.

    A basis label (s,p,d) need not be an energy ordering. Use only
    contiguous, measured ranks straddling a *common* chemical potential.
    A ridge solve asks whether the excess below that reference is closer
    to including an entire inner d shell than to excluding it. This
    proposes a search origin, never an electron count or an occupation.
    Partially filled shells and missing species keep the first trial.
    """
    if tuple(shells[:3]) != (0, 1, 2):
        return initial
    n = len(shells)
    evidence, counts = [], []
    for idx, deg, _, levels in rows:
        if levels[0] < reference < levels[-1]:
            row = np.zeros(len(elements))
            row[idx[::n]//n] = deg[::n]
            evidence.append(row)
            counts.append(np.count_nonzero(levels < reference))
    if len(evidence) < 2:
        return initial
    a = np.stack(evidence)
    s, p, d = (.5*(1.+_neutral_shell_table()[elements, 1:4])).T
    outer = s+3.*p+5.*d*(p == 0.)
    residual = np.asarray(counts) - a @ outer
    excess = np.linalg.solve(a.T@a + .1*np.eye(len(elements)), a.T@residual)
    closed = (d == 1.) & ((p == 0.) | (excess > 2.5)) & (a.sum(0) > 0.)
    if not closed.any():
        return initial
    # Open the outer s,p pair in units of the observed hybridization.
    # Let the same multiplet transport resolve both the old and new
    # starting levels. Damping retains the prior for barely sampled ions.
    seed = initial.copy()
    seed[closed, 2] = np.minimum(initial[closed, 1], reference-scale)
    seed[closed, 0] = np.maximum(initial[closed, 0], reference-.5*scale)
    seed[closed, 1] = reference+.5*scale
    updated = _band_rank_transport(rows, seed, scale, 1., 4)
    seed[closed] = .5*(seed[closed]+updated[closed])
    return seed


def _band_rank_transport(rows, fit, scale, strength, passes):
    """Alternate rank matching and pseudo-Huber IRLS in the on-site basis."""
    for _ in range(passes):
        acc = strength*fit
        count = np.broadcast_to(strength, fit.shape).copy()
        for index, deg, measured, energy in rows:
            order = np.argsort(fit.ravel()[index], kind="stable")
            slots = np.searchsorted(np.cumsum(deg[order]), measured, side="right")
            ids = index[order[slots]]
            weight = 1./np.hypot(1., (fit.ravel()[ids]-energy)/scale)
            np.add.at(acc.ravel(), ids, energy*weight)
            np.add.at(count.ravel(), ids, weight)
        fit = acc/count
    return fit


def _band_deep_shells(observations, elements, initial, reference, resolution, shells):
    """Robust atomic-limit inversion of *only* the well separated deep levels.

    Pair the sorted zero-hopping spectrum with the measured ranks. Each
    atom contributes whole spin and m multiplets. Re-assign after each
    robust least-squares step. No orbital character is read from a target.
    Deep levels determine the start, not the number of active electrons.
    Near the chemical potential the ordering is hybridization-dependent:
    smoothly return to the lower contacts there. No gate during training.
    """
    n = len(shells)
    scale = max(resolution, 1.e-4)
    t = np.clip(.5*((reference-initial)/scale-1.), 0., 1.)
    fade = t*t*(3.-2.*t)
    if not np.any(fade):
        return initial
    support = np.zeros(len(elements))
    rows = []
    for keys, deg, measured, energy, *_ in observations:
        # A list with holes does not determine a rank-by-rank population.
        # Such windows have already contributed valid one-sided contacts.
        if not np.array_equal(measured, np.arange(len(measured))):
            continue
        table = np.searchsorted(elements, keys//n)
        if np.any(table >= len(elements)) or not np.all(elements[table] == keys//n):
            # No rank contact for one of the species in this window.
            continue
        idx = table*n+keys%n
        support[table[::n]] += (deg[::n]/(2*shells[0]+1))**2
        rows.append((idx, deg, measured, energy))
    if len(rows) < 2:
        return initial
    fit = initial
    strength = np.maximum(.075*np.sqrt(support), 1.e-8)[:, None]
    fit = _band_rank_transport(rows, fit, max(scale, 2.), strength, 6)
    trial = initial+(fit-initial)*fade
    return _band_closed_subshell_trial(rows, elements, trial, reference, scale, shells)


def _band_multiplet_order(grid, weight, residual, degeneracy, origin):
    """Minimum integrated squared counting error for one element.

    The unknown is a subset of *whole* irreps below each energy, with
    nested subsets as energy increases. Adding d states at x, with m
    already below x, changes the cost on [x,stop) by
        d * integral( (2*m+d)*a**2 + 2*a*r ).
    Here a is this species' atomic fraction and r excludes that species.
    Two suffix integrals suffice for all possible orders. A small linear
    transport cost breaks ties for weakly identified shells. This runs
    once, outside autodiff. It does not constrain the learned order.
    """
    n = len(origin)
    def suffix(z):
        return np.append(np.cumsum((np.diff(grid)*z)[::-1])[::-1], 0.)
    norm = (weight*weight).sum(0)
    square, linear = suffix(norm), suffix(2.*(weight*residual).sum(0))
    ridge = .125*math.sqrt(float(norm.mean()))
    penalty = ridge*np.abs(origin[:, None]-grid)
    states = 1 << n
    cost = np.zeros((states, len(grid)))
    path = np.full(cost.shape, -1, np.int8)
    mass = np.zeros(states)
    for subset in range(1, states):
        trial = np.full(len(grid), np.inf)
        for j, d in enumerate(degeneracy):
            if subset & (1 << j):
                parent = subset ^ (1 << j)
                mass[subset] = mass[parent]+d
                candidate = cost[parent]+d*((mass[parent]+mass[subset])*square+linear+penalty[j])
                better = candidate < trial
                path[subset, better] = j
                np.minimum(candidate, trial, out=trial)
        np.minimum.accumulate(trial, out=cost[subset])
        path[subset, 1:][trial[1:] >= cost[subset, :-1]] = -1
    at, subset = len(grid)-1, states-1
    answer = origin.copy()
    while subset:
        j = int(path[subset, at])
        if j < 0:
            at -= 1
        else:
            answer[j] = grid[at]
            subset ^= 1 << j
    return answer


def _band_integrated_counts(observations, elements, prior, mu, scale, shells):
    """Resolve deep atomic multiplets by the TRAIN integrated state count.

    Counts per spin and atom are invariant under cell replication. A hole
    in the rank prefix prevents counting. Right censor at the last available
    level and one hybridization scale below the common chemical potential.
    Separated upper levels keep their own trial, not the censor boundary.
    """
    n = len(shells)
    if n > 6:  # bound the one-off subset search, never the orbital basis
        return prior
    mult = 2*np.asarray(shells)+1
    rows, levels = [], []
    for keys, deg, ids, energy, *_ in observations:
        if len(ids) < 2 or not np.array_equal(ids, np.arange(len(ids))):
            continue
        species = keys[::n]//n
        ix = np.searchsorted(elements, species)
        if np.any(ix >= len(elements)) or not np.all(elements[ix] == species):
            continue
        a = np.zeros(len(elements))
        a[ix] = deg[::n]/mult[0]
        rows.append(a)
        levels.append(np.maximum.accumulate(energy))
    if len(rows) < 2:
        return prior
    bottom, stop = min(e[0] for e in levels), mu-scale
    if bottom >= stop:
        return prior
    start = np.clip(prior, bottom, stop)
    grid = np.unique(np.clip(np.concatenate(levels+[start.ravel(), [stop]]), bottom, stop))
    if len(grid) > 384:
        grid = np.unique(np.r_[np.linspace(bottom, stop, 257), start.ravel()])
    mid = .5*(grid[1:]+grid[:-1])
    pop = np.stack(rows)
    size = pop.sum(1, keepdims=True)
    x = pop/size
    active = mid[None, :] < np.asarray([e[-1] for e in levels])[:, None]
    target = np.stack([np.searchsorted(e, mid) for e in levels])/size
    def counts(centres):
        return ((centres[..., None] <= mid)*mult[:, None]).sum(-2)
    residual = x@counts(prior)-target
    fit = prior.copy()
    order = np.argsort(-x.sum(0), kind="stable")
    for _ in range(3):
        previous = fit.copy()
        for i in order:
            keep = x[:, i] > 0.
            a = x[keep, i, None]
            weight = a*active[keep]
            if not weight.any():
                continue
            without = residual[keep]-a*counts(fit[i])
            result = _band_multiplet_order(grid, weight, without, mult, start[i])
            fit[i] = np.where(result == stop, np.maximum(prior[i], stop), result)
            residual[keep] = without+a*counts(fit[i])
        if np.array_equal(previous, fit):
            break
    return fit


def _band_atomic_centres(observations, shells):
    """A permutation-invariant cold start in the zero-hopping limit.

    Assume only for this trial that a site's multiplets are ordered as
    declared. If its first j shells contribute m levels, the m-th order
    statistic of the whole cell cannot exceed that site's j-th level.
    Lower observed ranks still give valid one-sided evidence. Use the
    tightest such contact across training structures, not an assignment
    of the entire spectrum to a particular set of orbitals. A level
    above the reported chemical potential is initially unresolved.
    Nothing bounds the trained energies or forces a shell ordering.
    """
    if len(observations) < 2 or any(row[-1] is None for row in observations):
        return None
    n = len(shells)
    formulas = {tuple(zip(a.tolist(), (b//np.gcd.reduce(b)).tolist())) for a,b,*_ in observations}
    if len(formulas) < 2:
        return None
    mu = float(observations[0][-1])
    if any(abs(row[-1]-mu) > 1.e-6 for row in observations):
        return None  # Different energy references need independent alignment.
    width = float(np.median([row[3].std() for row in observations]))
    if width <= 1.e-6:
        return None
    lower = np.full((119,n), -np.inf)
    support = np.zeros_like(lower)
    for keys, deg, idx, energy, variance, _ in observations:
        ids = (keys.reshape(-1,n)//n)[:,0]
        counts = np.cumsum(deg.reshape(-1,n),axis=1)
        where = np.searchsorted(idx, counts)-1
        known = where >= 0
        # k averages over a partial grid may not be monotone. Take
        # the greatest observed lower contact, never invent missing bands.
        levels = np.maximum.accumulate(energy)[np.maximum(where,0)]
        lower[ids] = np.maximum(lower[ids], np.where(known, levels, -np.inf))
        support[ids] += known
    elements = np.flatnonzero(support.any(1))
    if not len(elements):
        return None
    # One common reference observation tempers rare species. Even unseen
    # species retain the same low-shell trial. No labelled row is needed at inference.
    prior = np.full(n, mu)
    if n > 1:
        prior[0] -= width
    lower, count = lower[elements], support[elements]
    resolved = np.where(count > 0., np.minimum(lower, mu), prior)
    fit = prior+(resolved-prior)*(count/(count+1.))
    # Intra-cell hybridization need not vanish on a flat path or for
    # a molecule. Interpolate the resolved dispersion and spectral width
    # in log energy. The one-point limit uses the spectral width alone.
    dispersion = math.sqrt(float(np.mean([row[4] for row in observations])))
    scale = math.sqrt(width*dispersion) if dispersion > 1.e-6 else width
    fit = _band_deep_shells(observations, elements, fit, mu, scale, shells)
    fit = _band_integrated_counts(observations, elements, fit, mu, scale, shells)
    return elements, prior, fit, width, scale


def _band_radial_trial(observations, shells):
    """Resolve the observed ranks before adding empty radial copies.

    A second radial function of the same l extends the trial space. If
    all observed column ranks fit in the preceding complete multiplets,
    placing every new orbital at mu would insert a spurious degenerate
    manifold among those ranks. Use the high-energy complement of the
    measured *mean* spectrum for those copies only. This is a variational
    start, not an identification of DFT columns with atomic orbitals.
    """
    n = len(shells)
    primary = len(set(shells))
    if primary < n and observations and len(set(shells[:primary])) == primary:
        # Keep a whole multiplet when even one of its ranks is required.
        for k in range(primary, n):
            if any(int(row[2][-1]) >= int(row[1].reshape(-1, n)[:, :k].sum())
                   for row in observations):
                continue
            reduced = []
            for keys, deg, idx, energy, variance, mu in observations:
                z = keys[::n] // n
                new_keys = (z[:, None]*k + np.arange(k)).reshape(-1)
                new_deg = deg.reshape(-1, n)[:, :k].flatten()
                reduced.append((new_keys, new_deg, idx, energy, variance, mu))
            start = _band_atomic_centres(reduced, shells[:k])
            if start is None:
                break
            ids, prior, centres, width, scale = start
            ceiling = max(float(np.max(prior)), float(np.max(centres)),
                          max(float(np.max(row[3])) for row in observations))
            extra = ceiling + scale*np.arange(1., n-k+1.)
            lifted = np.column_stack((centres, np.broadcast_to(extra, (len(ids), n-k))))
            return ids, np.r_[prior, extra], lifted, width, scale
    return _band_atomic_centres(observations, shells)


def _band_training_trial(model, cfg, labels, stream, composite, train_data):
    """Bounded cold-start scan of the selected TRAIN split, never of evaluation rows."""
    if (cfg.mode == "base" or "band_hamiltonian" not in getattr(model, "active_sockets", ())
            or not _quantum_weight(cfg, "w_band_hamiltonian")
            or "band_eigenvalues_ev" not in labels or "hamiltonian_realspace_ev" in labels):
        return None
    head = model.socket_modules["band_hamiltonian"]
    if (not all(getattr(head, name).requires_grad for name in ("onsite", "shell_energy", "species_energy", "radial"))
            or any(torch.count_nonzero(p) for p in head.parameters())):
        return None
    plan = composite.large_plan if composite is not None else stream
    obs, distances = [], []
    # The scan is bounded independently of the training graph count. Only
    # 1-D level averages survive each record. No EPC data or graphs are cached.
    def sample(rows):
        rows = np.sort(np.asarray(rows, dtype=np.int64))
        if len(rows) > 512:
            rows = rows[np.linspace(0, len(rows)-1, 512, dtype=int)]
        return rows
    def add(z, record):
        entry = _band_atomic_observation(z, record, head.shells, head.soc)
        if entry is not None:
            obs.append(entry)
    if plan is not None:
        ids = composite.train_large_indices if composite is not None else plan.train_indices
        support = plan.label_masks.get("band_eigenvalues_ev")
        if support is None:
            return None
        ids = np.asarray(ids, dtype=np.int64)
        ids = sample(ids[np.asarray(support, bool)[ids]])
        if len(ids) < 2:
            return None
        with h5py.File(plan.path, "r") as handle:
            available = _quantum_layout(handle)
            if "H_realspace" in available or "eigenvectors" in available:
                return None
            keys = ("eigenvalues", "band_indices", "k_points", "k_weights", "fermi_ev", "enable_soc", "mean_potential_ev",
                    "energy_zero_ev", "vbm_ev", "active_electrons", "n_occupied", "band_gap_ev", "direct_gap_ev")
            layout = {k:available[k] for k in keys if k in available}
            s = handle["structures"]
            geometry = set(ids[np.linspace(0, len(ids)-1, min(24,len(ids)), dtype=int)])
            for i in ids:
                a, b = map(int, plan.atom_ptr[i:i+2])
                rec = _read_quantum_record(handle, int(i), layout)
                z = np.asarray(s["atomic_numbers"][a:b], int)
                add(z, rec)
                if i in geometry and b > a:
                    xyz = np.asarray(s["positions"][a:b], float)
                    cell = np.asarray(s["cell"][i], float).reshape(3,3) if "cell" in s else np.zeros((3,3))
                    pbc = np.asarray(s["pbc"][i], bool).reshape(3) if "pbc" in s else np.zeros(3, bool)
                    if not np.isfinite(xyz).all() or not np.isfinite(cell).all():
                        continue
                    pbc &= (np.linalg.norm(cell, axis=1) > 1.e-8)
                    conf = SimpleNamespace(atomic_numbers=z, positions=xyz, cell=cell, pbc=tuple(pbc))
                    ij, shifts = _configuration_neighbor_topology(conf, cutoff=cfg.model.r_max)
                    length = np.linalg.norm(xyz[ij[1]]+shifts-xyz[ij[0]], axis=-1)
                    nn = np.full(len(z), np.inf)
                    np.minimum.at(nn, ij[0], np.where(length>1.e-6, length, np.inf))
                    distances.extend(nn[np.isfinite(nn)])
    else:
        for i in sample(range(len(train_data))):
            atom = train_data[int(i)]
            records = _quantum_records(atom)
            if not records or getattr(atom,"atomic_numbers",None) is None:
                continue
            if "eigenvectors" in records[0].inputs or "hamiltonian_realspace_ev" in records[0].targets:
                return None
            add(_mlx_numpy_of(atom.atomic_numbers), records[0])
            if len(obs) <= 24:
                src,dst = atom.edge_index
                length = (atom.positions[dst]+atom.shifts-atom.positions[src]).norm(dim=-1)
                nn = length.new_full((len(atom.positions),), math.inf)
                nn.scatter_reduce_(0,src,torch.where(length>1.e-6,length,torch.inf),reduce="amin")
                distances.extend(_mlx_numpy_of(nn[torch.isfinite(nn)]))
    result = _band_radial_trial(obs, head.shells)
    if result is None:
        return None
    return result, float(np.median(distances)) if len(distances) else None, len(obs)


# Dimensionless search directions at the singular origin of a zero
# Hamiltonian. Keys describe orbital support, never species or targets.
_BAND_PRIOR_TEMPLATES = {
    "isolated":dict(scale=.75,ds=.60),
    "elemental":dict(scale=.45,ds=.55),
    "sd":dict(scale=.30,ds=.43),
    "extended":dict(scale=.9,ds=.50),
    "d":dict(scale=1.,ds=.30),
    "compact":dict(scale=1.,ds=0.),
}


def _band_prior_template(spec):
    """Serializable train-only initial radial scale and d–s mixing. No element keys."""
    if spec is None:
        return None
    if isinstance(spec,str):
        if spec not in _BAND_PRIOR_TEMPLATES:
            raise ValueError("Unknown band prior template")
        spec = _BAND_PRIOR_TEMPLATES[spec]
    if not isinstance(spec,dict) or set(spec)!={"scale","ds"}:
        raise ValueError("A custom orbital search direction needs scale and ds")
    t = {k:float(x) for k,x in spec.items()}
    if not 0.<t["scale"]<=4. or not 0.<=t["ds"]<=2.:
        raise ValueError("Invalid radial scale (0,4] or mixing [0,2]")
    return t


@torch.no_grad()
def _apply_band_training_trial(head, trial, template=None):
    (ids, prior, centres, width, residual), nearest, _ = trial
    head.shell_energy.copy_(head.shell_energy.new_tensor(prior))
    head.species_energy.index_copy_(0, torch.as_tensor(ids, device=head.species_energy.device),
                                    head.species_energy.new_tensor(centres)-head.shell_energy)
    # This is a search radius, not an assumption of a complete Brillouin-zone trace.
    scale = min(12., max(.1, min(width, residual)))
    radial = np.linspace(0., head.radius, head.radial.shape[0])
    r0 = nearest if nearest is not None else math.sqrt(4.*7.619964/scale)
    x = radial/max(.25, min(r0, .85*head.radius))
    profile = (scale/3.)*1.09/(x*x+.09)*np.exp(-11.*np.maximum(x-1., 0.)**2)
    prior = _band_prior_template(template) or _BAND_PRIOR_TEMPLATES["d"]
    trial = prior["scale"]*profile[:,None]*_two_centre_tables(head.shells,ds=prior["ds"])[3][None]
    head.radial.copy_(head.radial.new_tensor(trial))
    if head.soc and head.soc_shell.requires_grad:
        head.soc_shell.copy_(head.onsite.new_tensor([-.002*scale if l else 0. for l in head.shells]))


def _band_bond_trial(head, records, batch=None, template=None):
    """Choose a localized, symmetry preserving tangent at the degenerate origin.

    Only training labels determine the common energy zero and energy scale.
    The centre of the trial radial decay is the typical nearest bond in the
    first labelled minibatch. No k-path is fitted here. Every reduced
    coefficient can move independently afterwards.
    """
    centres, spreads, filling = [], [], []
    orbitals = sum(2*l+1 for l in head.shells)
    distances = []
    if batch is not None:
        src, dst = batch.edge_index
        r = (batch.positions[dst]+batch.shifts-batch.positions[src]).norm(dim=-1)
        r = torch.where(r > 1.e-6, r, torch.full_like(r, float("inf")))
        nearest = r.new_full((len(batch.positions),), float("inf"))
        nearest.scatter_reduce_(0, src, r, reduce="amin")
        distances = nearest.detach().cpu().numpy()
    for i, record in enumerate(records):
        item = record.targets.get("band_eigenvalues_ev")
        if item is None:
            continue
        data, valid = item
        seen = data[valid]
        if seen.size < 2 or np.ptp(seen) <= 1.e-6:
            continue
        centres.append(float(seen.mean()))
        spreads.append(float(seen.std()))
        occ = record.inputs.get("n_occupied", 0)
        if occ:
            size = (int(batch.ptr[i+1]-batch.ptr[i]) if batch is not None else None)
            if size:
                filling.append(occ/(size*(2 if head.soc else 1)))
            elif "band_indices" not in record.inputs:
                filling.append(occ*orbitals/data.shape[-1])
    if not spreads:
        return False
    centre = float(np.median(centres))
    width = float(np.clip(np.median(spreads), .1, 12.))
    filled = float(np.median(filling)) if filling else 0.
    # If the occupied subspace extends well past half the s+p manifold,
    # seed both d hopping and hybridization to avoid flat intruder bands.
    d_trial = 2 in head.shells and (filled > 2.5 or 1 not in head.shells)
    levels = []
    for i, l in enumerate(head.shells):
        if l in head.shells[:i] and l != 0:
            level = 2.25+.3*l
        elif l == 0:
            level = -.75 if i == 0 else 1.75
        elif l == 1:
            level = .25
        else:
            level = .25 if d_trial else 1.75
        levels.append(centre + width*level)
    extended = not d_trial and _band_extended_trial(head, records, batch, levels, centre, width)
    if head.shell_energy.requires_grad:
        head.shell_energy.copy_(head.onsite.new_tensor(levels))
    r = np.linspace(0., head.radius, head.radial.shape[0])
    known = np.asarray(distances)
    known = known[np.isfinite(known)]
    # Inverse-square hopping with a smooth core and a faster tail beyond
    # the first shell. The subsequent learned radial functions are free.
    r0 = float(np.median(known)) if known.size else math.sqrt(4.*7.619964/width)
    r0 = max(.25, min(r0, .85*head.radius))
    x = r/r0
    profile = (width/3.)*1.09/(x*x+.09)*np.exp(-11.*np.maximum(x-1., 0.)**2)
    contacts = []
    isolated = _band_isolated_manifold(head, records, batch, width, contacts=contacts)
    # Separated shells require an independent d-hybridization scale. These
    # ratios seed the first optimizer step only, on the same radial grid.
    custom = _band_prior_template(template)
    if isolated:
        _band_ligand_trial(head, batch, contacts, r0)
        key = "isolated"
    elif _band_elemental_trial(head, records, batch):
        key = "elemental"
    elif _band_sd_trial(head, records, batch, width):
        key = "sd"
    else:
        profile *= _band_shell_trial(head, records, batch, width, filled)
        key = "extended" if extended else "d" if d_trial else "compact"
    selected = custom or _BAND_PRIOR_TEMPLATES[key]
    profile *= selected["scale"]
    ds = selected["ds"]
    trial = profile[:, None]*_two_centre_tables(head.shells, ds=ds)[3][None]
    if head.radial.requires_grad:
        head.radial.copy_(torch.as_tensor(trial, dtype=head.radial.dtype, device=head.radial.device))
    if head.soc and head.soc_shell.requires_grad:
        # In this real convention L=-i epsilon. A spin-independent trial
        # alone leaves the trace derivative of every Kramers pair at zero.
        head.soc_shell.copy_(head.onsite.new_tensor([-.002*width if l else 0. for l in head.shells]))
    return True


@torch.no_grad()
def _epc_stretch_trial(head, band):
    """Initialize a *new* radial response from the two-centre hopping.

    For a softened inverse-square hopping, d log|t|/dr = -2r/(r²+a²).
    Match this local slope at the shared radial knots (a=0.35 Å), undoing
    the response envelope once. Do not differentiate the learned spline:
    its variation between equilibrium shells need not be a force constant.
    The second, ligand-induced on-site block remains free at zero.
    """
    if not head.bond_response.requires_grad:
        return
    values = band.radial
    k, width = values.shape
    if (head.shells != band.shells or head.radius != band.radius or
            head.bond_response.shape != (k, 2*width)):
        raise ValueError("Band and EPC radial channels must use the same orbitals, knots and cutoff")
    r = torch.linspace(0., head.radius, k, dtype=values.dtype, device=values.device)
    log_slope = -2.*r/(r*r+.35**2)
    start = (log_slope[:, None]*values)/_epc_stretch_scale(r)[:, None]
    head.bond_response[:, :width].copy_(start.clamp(-1., 1.))
