

class _BandGradGate(torch.autograd.Function):
    """On the isolated route replay only the band readout in backward."""
    @staticmethod
    def forward(ctx,h,s,plan,route,replay,*params):
        ctx.save_for_backward(h,s,*params)
        ctx.plan,ctx.route,ctx.replay=plan,route,replay
        return h,s

    @staticmethod
    def backward(ctx,dh,ds):
        h,s,*params=ctx.saved_tensors
        dh,ds=_inline_cotangent(h,s,dh,ds,ctx.plan,ctx.route,torch)
        if ctx.replay is None:
            return dh,ds,None,None,None
        with torch.enable_grad():
            hh,ss=ctx.replay()
            scalar=(hh*dh).sum()+(ss*ds).sum()
            grads=(torch.autograd.grad(scalar,params,allow_unused=True) if scalar.requires_grad
                   else (None,)*len(params))
        return None,None,None,None,None,*grads


def _inline_torch_band(band,plan,route,socket,graph,moments,precise_blocks):
    if route is None:
        return band
    h,s=band["H_realspace"],band["S_realspace"]
    if not route.active or not torch.is_grad_enabled():
        h,s=h.detach(),s.detach()
    elif route.isolate:
        # Retain inputs, never the message-passing tape or the path solve.
        frozen=graph.detach()
        moment=None if moments is None else moments.detach()
        def replay():
            values=socket.realspace(frozen,moment,epc_precision=precise_blocks)
            return _inline_plain_blocks(values,plan,torch)
        active=tuple(p for p in socket.parameters() if p.requires_grad)
        h,s=_BandGradGate.apply(h.detach(),s.detach(),plan,route,replay,*active)
    else:
        h,s=_BandGradGate.apply(h,s,plan,route,None)
    return dict(band,H_realspace=h,S_realspace=s)


def _inline_mlx_band(h,s,plan,route):
    """Native VJP on the assembled blocks, after joining all MLX packets."""
    if not route.active:
        return mx.stop_gradient(h),mx.stop_gradient(s)
    @mx.custom_function
    def gate(a,b):
        return a,b
    @gate.vjp
    def adjoint(primals,cotangents,outputs):
        with MLXEngine._Scope(mx.cpu) if primals[0].dtype==mx.float64 else nullcontext():
            return _inline_cotangent(*primals,*cotangents,plan,route,mx)
    return gate(h,s)


def _inline_panels(plan,pbc,reciprocal,width,xp):
    """Bucket identical response shapes. Each charge constraint stays local.

    Limit the sixteen-bin table to 2**20 scalars per packet. The one-row
    path has its own bin tiling. Never extend the orbital basis by zeros.
    """
    groups={}
    for i,r in enumerate(plan):
        if not r.occupied:
            continue
        sites=r.nodes.stop-r.nodes.start
        axes=tuple(map(bool,pbc[i]))
        key=axes,sites,r.occupied,r.orthogonal
        if _band_support(r) is not None or not hasattr(xp,"vmap"):
            key+=i,
        groups.setdefault(key,[]).append(i)
    for key,indices in groups.items():
        axes,sites=key[:2]
        grid,w=_optical_population_rule(axes,reciprocal,counts=True)
        size=max(1,min(32,(1<<16)//(len(grid)*(width*sites)**2)))
        for j in range(0,len(indices),size):
            yield tuple(indices[j:j+size]),grid,w


def _inline_packet(items,indices,occupied,w,sites,support,spinor,xp,cache,adjoint,panels,trace_only):
    """Only map the smooth response over graphs. Solve the detached pencil once.

    A replay tape is scoped to this MLX call. Cache at most 6 MiB of
    spectral frames. A rejected packet can always be regenerated.
    """
    a=_ArrayOps(xp,items[0][0])
    k=len(items[0][0])
    count=len(items)
    def join(j):
        if items[0][j] is None:return None
        return items[0][j] if count==1 else a.concat([row[j]for row in items])
    h,s=join(0),join(1)
    key=("inline_basis",indices)
    frame=None if cache is None else cache.get(key)
    if frame is None:
        frame=_band_eigh(a.stop(h[:,0]),None if s is None else a.stop(s[:,0]),xp)
        if cache is not None and not adjoint and cache.get("basis_budget",0)>0:
            need=sum(math.prod(part.shape)for part in frame)*(8 if h.dtype==xp.float64 else 4)
            if need<=cache["basis_budget"]:
                cache[key]=tuple(map(a.stop,frame))
                cache["basis_budget"]-=need
    def one(h0,e,c,*extra):
        metric=None if s is None else extra[0]
        local=None if items[0][2] is None else extra[-1]
        collector=[] if panels else None
        z=_inline_features(h0,metric,occupied,w,sites,xp,spinor=spinor,support=support,
                           site=local,adjoint=adjoint,frame=(e,c),panels=collector,trace_only=trace_only)
        return (() if trace_only else tuple(vars(z).values()))+tuple(collector or ())
    if count==1:
        extra=[q for q in items[0][1:] if q is not None]
        return (one(h,*frame,*extra),)
    args=[q.reshape(count,k,*q.shape[1:])for q in (h,*frame,s) if q is not None]
    if items[0][2] is not None:
        args.append(a.stack([z[2]for z in items]))
    mapped=xp.vmap(one)(*args)
    return tuple(tuple(x[i]for x in mapped)for i in range(count))


def _inline_from_band(band,plan,positions,cells,pbc,features,shells,spinor,local,reciprocal,xp,
                      *,adjoint=False,cache=None,panels=None,trace_only=False):
    """Compact independent torus probes. No target energies or k paths enter.

    Cache only detached results and only for replay of the same MLX call.
    An unobserved occupation count supplies the additive identity.
    """
    if cache is not None and not adjoint and "inline_frame" in cache:
        return cache["inline_frame"]
    h,s=band["H_realspace"],band["S_realspace"]
    op=_ArrayOps(xp,h)
    if not adjoint:
        h,s,positions,cells,features=map(op.stop,(h,s,positions,cells,features))
        if local is not None:local=op.stop(local)
    nodes=plan[-1].nodes.stop
    contexts=[None]*len(plan)
    traces=[None]*len(plan) if panels is not None else None
    for i,row in enumerate(plan):
        if not row.occupied:
            z=op.const(np.zeros((row.nodes.stop-row.nodes.start,1)))
            t=op.const(np.zeros((1,16)))
            contexts[i]=BandInlineContext(z,z,t,op.const(np.zeros((1,3,3))),t,op.const([0.]))
            if traces is not None:traces[i]=z
    def jet(i,grid):
        row=plan[i]
        idx=op.index(np.r_[np.arange(row.nodes.start,row.nodes.stop),nodes+row.edges])
        site=None
        if local is not None and not trace_only:
            site=_ipa_site_matrix(features[row.nodes],local,shells,spinor,xp)
            site=_physical_bloch(site,row,xp)
        phase=None
        if not trace_only and "_position_vertices" in band:
            phase=_band_phase(grid,row.offset,h,xp)
            site=_ipa_position_jet(band["_position_vertices"][i],row,grid,positions[row.nodes],
                                   cells[i],phase,False,xp)[0]
        if trace_only:
            hj=_bloch_blocks(h[idx],row,grid,xp)[:,None]
            sj=None if row.orthogonal else _bloch_blocks(s[idx],row,grid,xp)[:,None]
        else:
            hj,sj=_ipa_jet(h[idx],None if row.orthogonal else s[idx],row,grid,positions[row.nodes],
                           cells[i],xp,second=False,phase=phase)
        return hj,sj,site
    for indices,grid,w in _inline_panels(plan,pbc,reciprocal,h.shape[1],xp):
        row=plan[indices[0]]
        packet=_inline_packet([jet(i,grid)for i in indices],indices,row.occupied,w,
                              row.nodes.stop-row.nodes.start,_band_support(row),spinor,xp,
                              cache,adjoint,traces is not None,trace_only)
        for i,v in zip(indices,packet):
            if traces is not None:
                traces[i]=v[-1]
                v=v[:-1]
            if not trace_only:contexts[i]=BandInlineContext(*v)
    if traces is not None:
        panels.extend(traces)
    if trace_only:return None
    out=BandInlineContext(*(op.concat([getattr(q,k)for q in contexts])
                             for k in BandInlineContext.__dataclass_fields__))
    if cache is not None and not adjoint:
        if xp is not torch:
            mx.eval(*vars(out).values())
        cache["inline_frame"]=out
    return out


def _optical_population_probes(band, plan, pbc, reciprocal, xp, job):
    """Detached traces in the probe frame, tiled in O(N_sites * N_band) storage.

    Reuse the extrema for the IPA occupation guard. Spectral tiles do not
    reconstruct any complex eigenvectors in MLX. Retain only one population
    vector and three extrema across a training forward and its adjoint.
    """
    tape = job.get("tape")
    if tape is not None and 'probe_trace' in tape:
        return tape['probe_trace']
    stop = torch.detach if xp is torch else mx.stop_gradient
    h,s = stop(band["H_realspace"]), stop(band["S_realspace"])
    total = plan[-1].nodes.stop
    pops,extrema = [],[]
    wide = _epc_guard_digits(h, xp)
    with (MLXEngine._Scope(mx.cpu) if xp is not torch else torch.no_grad()):
        for i,row in enumerate(plan):
            if not row.occupied:
                pops.append(_barray(np.zeros(row.nodes.stop-row.nodes.start),h,xp))
                extrema.append(None)
                continue
            ids = _bindex(np.r_[np.arange(row.nodes.start,row.nodes.stop),total+row.edges],h,xp)
            def take(v):
                a = v[ids]
                if wide:
                    return a.double() if xp is torch else a.astype(mx.float64)
                return a
            points,weights = _optical_population_rule(pbc[i],reciprocal)
            probe = replace(row,k=points,population_weights=weights,population_softness=.05)
            _,(_,direct,v,c,_,pop) = _band_spectral_tiles(
                take(h),None if row.orthogonal else take(s),probe,xp,graph=i,budget=[0])
            pops.append(pop.to(h) if xp is torch else pop.astype(h.dtype))
            extrema.append((v,c,direct))
        out = _bcat(pops,0,xp).reshape(-1,1),tuple(extrema)
        if tape is not None:
            if xp is not torch:
                mx.eval(out[0],*[v for edges in extrema if edges for v in edges])
            tape['probe_trace'] = out
    return out

def _ipa_band_needed(mode, batch):
    return (mode != "off" and not getattr(batch, "_curvature_probe", False)
            and getattr(batch, "_band_snapshot", None) is None)


def _ipa_job(batch, mode, training, default_axis, count):
    """Per-call constant metadata. Missing occupations never imply half filling."""
    derivatives = [False]*count
    if mode == "joint_diff":
        for i, record in enumerate(_quantum_records(batch) or ()):
            field = record.targets.get("band_eigenvalues_ev")
            if field is not None:
                derivatives[i] = bool(np.any(field[1]))
    axis = _shg_axis_flags(getattr(batch, "shg_energy_reference", None), default_axis, count)
    native = getattr(batch, "bse_native_axis", None)
    if torch.is_tensor(native):
        native = native.detach().cpu().numpy()
    native = np.broadcast_to(np.asarray(False if native is None else native, bool).reshape(-1), (count,))
    eta = _bse_observation_width(batch)
    obs = np.zeros(count) if eta is None else np.broadcast_to(eta, (count,))
    seed = getattr(batch, "_ipa_mesh_seed", None) if training else None
    job=dict(mode=mode, grad=derivatives, shg=axis, native=native, eta=obs, seed=seed,training=bool(training))
    job["bse_frames"] = _bse_frames(batch)
    records=_quantum_records(batch) or ()
    if any(getattr(rec,"optical_cubature",None) is not None for rec in records):
        if len(records)!=count:raise ValueError("Incomplete optical cubature batch")
        numbers=_mlx_numpy_of(batch.atomic_numbers).reshape(-1)
        ptr=_mlx_numpy_of(batch.ptr)
        rules=[getattr(rec,"optical_cubature",None) for rec in records]
        for i,rule in enumerate(rules):
            if rule is not None and not np.array_equal(numbers[ptr[i]:ptr[i+1]],rule.pose[:-3,0]):
                raise ValueError("Optical cubature species or atom ordering changed")
        job["cubature"]=rules
    return job


def _mlx_ipa_row_replay(solve,args,record):
    """Checkpoint ONE live optical readout, including its learned vertices.

    The outer tape stores the small integrated observables. Materialize
    each local pullback before entering the next structure so that a batch
    cannot retain all of its spectral graphs on the Metal allocator.
    """
    keys=tuple(record)
    slots=tuple(i for i,x in enumerate(args) if x is not None)
    def flatten(*values):
        live=[None]*len(args)
        for i,q in zip(slots,values):live[i]=q
        out=solve(*live)
        return tuple(out[k]for k in keys)
    @mx.custom_function
    def call(*values):
        return tuple(record[k]for k in keys)
    @call.vjp
    def pull(primals,cotangents,outputs):
        # Include the real-space position operator as an input. Closing
        # over a vertex would erase its response to an ionic displacement.
        with MLXEngine._Scope(mx.cpu) if primals[0].dtype==mx.float64 else nullcontext():
            grad=mx.vjp(flatten,list(primals),list(cotangents))[1]
            return _mlx_ipa_adjoint_buffers(grad)
    return dict(zip(keys,call(*(args[i]for i in slots))))


def _ipa_row_data(solver, inputs, row, job, index, pbc, grids, onsite, shells, spinor, xp):
    h, s, xyz, cell, features, eta, offset, qp = inputs
    mode = job["mode"]
    stop = torch.detach if xp is torch else mx.stop_gradient
    # Distinguish a true differentiable test of the solver from its conservative
    # training adjoint. Never use optical gradients alone to refit the bands.
    def supervised(x):
        route=job.get("route")
        if route is not None:
            return x if route.active and route.supervised[index] else stop(x)
        if mode == "joint_diff" and job["grad"][index]:
            return stop(x)+.05*(x-stop(x))
        return stop(x)
    h = supervised(h)
    s = supervised(s) if s is not None else None
    site = None
    if onsite is not None:
        site = _ipa_site_matrix(supervised(features), onsite, shells, spinor, xp)
    if mode == "pretrain":
        eta = stop(eta)
        if site is not None:
            site = stop(site)
    # The usual frozen teacher has only two spectral tangents, one in
    # lifetime and one in scissor energy. Integrate these alongside the
    # spectrum. Do not retain any k-resolved AD tape. A learned position
    # operator or shifted SHG needs the general vertex derivative.
    constant = (mode == "pretrain" or (mode == "residual" and site is None and
                                       not (job["shg"][index] and "shg" in grids)))
    frozen = None
    if constant:
        frozen = bool(mode != "pretrain" and
                      (torch.is_grad_enabled() if xp is torch else job.get("tape") is not None))
    seed = None if job["seed"] is None else int(job["seed"])+index
    panels=None
    def solve(hh, ss, xx, cc, aa, width, scissor, reference, vertex, readout):
        values = solver(hh, ss, row, xx, cc, pbc, grids, xp=xp, eta=width, seed=seed,
                        rule=job["cubature"][index] if solver.cubature and "cubature" in job else None,
                        shells=shells,
                        bse_shift=scissor, shg_shift=reference, spinor=spinor, site=aa,
                        observation_delta=readout,
                        position_residual=vertex,_panels=panels,
                        time_reversal=job["reciprocal"], observed_eta=float(job["eta"][index]) or None,
                        edge_witness=job.get("edge_witness"), _frozen=frozen, _probed=job.get("edge_witness") is not None,
                        _evidence=job.get("veto"),_feedback=bool(
                            mode=="joint_diff" and job["grad"][index] and job.get("vjp",True) and
                            (job.get("route") is None or job["route"].active and job["route"].supervised[index])))
        return values
    args = (h, s, supervised(xyz), supervised(cell), site, eta, offset,
            qp if job["shg"][index] else xp.zeros_like(qp), job.get("position_residual"),
            None if job.get("observation_delta") is None else job["observation_delta"][index])
    if frozen is not None:
        # Scope the cache to this one MLX call and its adjoint. A new
        # epoch, geometry, stochastic k draw or parameter update never
        # reuses stale spectra. Torch consumes these derivatives directly.
        tape = job.get("tape")
        if tape is not None and index in tape:
            data = tape[index]
        else:
            data = solve(*(None if x is None else stop(x) for x in args))
            if tape is not None:
                mx.eval(data)
                tape[index] = data
        values = {k: v for k, v in data.items() if not k.endswith(("_eta", "_shift"))}
        if frozen:
            for param, suffix in ((eta, "_eta"), (offset, "_shift"), (args[-1], "_sensor_shift")):
                if param is None:
                    continue
                delta = param-stop(param)
                for k, value in values.items():
                    if k+suffix in data:
                        values[k] = value+delta*data[k+suffix]
        return values
    tape=job.get("tape")
    route=job.get("route")
    if (xp is not torch and tape is not None and mode=="joint_diff" and job["grad"][index]
            and (route is None or (route.active and route.supervised[index]))):
        key=("live_ipa",index)
        panels=tape.setdefault(("panels",index),{})
        if not job.get("vjp",True):
            values=solve(*args)
            mx.eval(values)
            tape[key]={k:mx.stop_gradient(v)for k,v in values.items()}
            return values
        if key in tape:
            return _mlx_ipa_row_replay(solve,args,tape[key])
    if xp is torch:
        if torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in args):
            # Keep only the small optical output and the existing block inputs
            # between forward and adjoint. Recompute one structure at a time.
            from torch.utils.checkpoint import checkpoint
            return checkpoint(solve, *args, use_reentrant=False, preserve_rng_state=False)
    return solve(*args)


def _ipa_fuse(optical, band, plan, positions, cells, pbc, measures, parallel, features,
              params, grids, active, cfg, job, shells, spinor, damping, resolution, xp, pooled, size, owner):
    """Single reduction and fusion for Torch and MLX, including masked rows."""
    solver = BandOpticalBaselineSolver(cfg)
    if job["mode"] == "pretrain":
        solver.local_fields = False
    job = dict(job, reciprocal=not (spinor and job.get("magnetic", False)))
    stop = torch.detach if xp is torch else mx.stop_gradient
    exp = torch.exp if xp is torch else _mlx_exp
    conserving=solver.mixing_rule=="conserving"
    eta = (xp.ones_like(params["ipa_eta_shift"]).reshape(())*solver.eta if conserving else
           solver.eta*exp(2.*xp.tanh(params["ipa_eta_shift"]*.5)))
    channels = {name: grid.reshape(-1) for name, grid in grids.items()
                if name in _SPECTRUM_SOCKETS and _SPECTRUM_SOCKETS[name] in active and grid.shape[0]}
    shift, native = job["shifts"]
    # The instrument evaluates only the resonant readout on the native
    # axis. Shift neither the Hamiltonian nor the occupancy test a second
    # time. Both teacher and residual see the same predicted displacement.
    sensor = None
    frames = job.get("bse_frames")
    if frames is not None and "bse" in channels and np.any(job["eta"] > 0.):
        sensor = _bse_resonant_grid(xp.zeros_like(shift[:1]), frames, optical["qp_direct_gap_ev"],
                                    optical["direct_gap_ev"], optical["ipa_direct_gap_ev"], xp)[:, 0]
        job["observation_delta"] = sensor
    cache = job.get("frozen_rows")
    if cache is not None:
        screened = solver.microscopic and job["mode"]!="pretrain"
        axes=job.get("photon_axes",channels)
        sample={k:axes[k] for k in channels}
        span = job.get("driven_ev")
        if screened and span is None:span=CollectiveOpticalResidues.required_edge(sample,xp)
        stretch=(_ipa_reciprocal_scale(cache,solver.eta,span,pooled,params,xp)
                 if screened and conserving else None)
        pairs = job.get("electron_hole") if "bse" in channels else None
        primary = {k:v for k,v in sample.items() if k!="bse"} if pairs else sample
        shared = {"budget":6<<20} if xp is not torch and len(cache)>1 else None
        hot=("shg" in channels and len(channels["shg"])>=16 and
             (xp is not torch or eta.device.type=="cpu") and
             any(isinstance(t,FrozenOpticalTransitions) and t.thermal is not None for t in cache))
        bounds=(_ipa_line_bounds(channels,eta,xp,job.get("tape"),job.get("photon_bounds")) if hot or
                any(isinstance(t,_IndexedOpticalFrame) for t in cache) else None)
        if hot and xp is torch:
            bounds=float(eta.detach()),{k:(float(w.detach().min()),float(w.detach().max()))
                                        for k,w in sample.items()}
        rows = [table.response(primary if pairs and pairs[i].gap>_IPA_DEG_EV else sample,
                               eta, native[i] if job["native"][i] else shift[i], xp,
                               observation=float(job["eta"][i]) or None, window=solver.window, local_fields=solver.local_fields,
                               observation_delta=None if sensor is None else sensor[i],
                               microscopic=screened, **({"_driven_ev":span,"_optical_stretch":(
                                   None if stretch is None else stretch[i])} if screened else {}),
                               _adjoint=job["mode"]!="pretrain" and (xp is torch or job.get("tape") is not None),
                               **({"_strip": _ipa_strip_state(job,("line",i),xp),"_bounds":bounds,"_shared":shared}
                                  if isinstance(table,_IndexedOpticalFrame) or hot else {}))
                for i, table in enumerate(cache)]
        return _ipa_blend(optical, rows, pbc, measures, parallel, params, channels, job["mode"],
                          damping, resolution, xp, pooled, size, field_model=solver.field_model,
                          mixing_rule=solver.mixing_rule, positions=positions, owner=owner, paired=(pairs,eta,job) if pairs else None,
                          packets=job.get("student"),atom_counts=tuple(len(f.pose)-3 for f in cache)
                          if solver.field_model in ("site_rpa","site_all") else None)
    blocks, overlaps = band["H_realspace"], band["S_realspace"]
    count = plan[-1].nodes.stop
    onsite = params["ipa_local"] if cfg.optical_local_dipoles else None
    rows = []
    for i, row in enumerate(plan):
        if not row.occupied:
            rows.append({})
            continue
        ids = _bindex(np.r_[np.arange(row.nodes.start, row.nodes.stop), count+row.edges], blocks, xp)
        args = (blocks[ids], None if row.orthogonal else overlaps[ids], positions[row.nodes],
                cells[i], features[row.nodes], eta, native[i] if job["native"][i] else shift[i], shift[i])
        witness = job["extrema"][i] if "extrema" in job else None
        veto = None
        if row.solve and all(k in band for k in ("vbm_ev","cbm_ev","band_direct_gap_ev")):
            veto = tuple(stop(band[k][i]) for k in ("vbm_ev","cbm_ev","band_direct_gap_ev"))
        vertex=band["_position_vertices"][i] if "_position_vertices" in band else None
        rows.append(_ipa_row_data(solver,args,row,dict(job,edge_witness=witness,veto=veto,position_residual=vertex),
                                  i,pbc[i],channels,onsite,shells,spinor,xp))
    return _ipa_blend(optical, rows, pbc, measures, parallel, params, channels, job["mode"],
                      damping, resolution, xp, pooled, size, field_model=solver.field_model,
                      mixing_rule=solver.mixing_rule, positions=positions, owner=owner, context=job.get("inline_context"),
                      atom_counts=tuple(t.nodes.stop-t.nodes.start for t in plan)
                      if solver.field_model in ("site_rpa","site_all") else None)


def _ipa_blend(optical, rows, pbc, measures, parallel, params, channels, mode, damping, resolution, xp, pooled, size,
               *, field_model="legacy", positions=None, owner=None, paired=None, packets=None,
               mixing_rule="additive",context=None,atom_counts=None):
    """Combine extensive response tensors in a single physical frame.

    Only the electronic susceptibility is added. Never add a second vacuum
    permittivity, ionic increment or phenomenological Drude background.
    """
    stop = torch.detach if xp is torch else mx.stop_gradient
    zero = xp.zeros_like(measures)
    def collect(key, shape=(), fallback=None):
        fill = _barray(np.zeros(shape), measures, xp)
        return _bstack([row.get(key, row.get(fallback, fill)) for row in rows], 0, xp)
    valid = _barray([float(bool(row)) for row in rows], measures, xp)
    shg_valid = collect("shg_valid")
    plasma = parallel @ collect("plasma", (3, 3)) @ parallel
    output = dict(optical, ipa_active=valid, ipa_shg_active=shg_valid,
                  ipa_mesh_gap_ev=stop(collect("mesh_gap_ev", fallback="gap_ev")),
                  ipa_mesh_direct_ev=stop(collect("mesh_direct_ev", fallback="direct_gap_ev")),
                  ipa_guarded_gap_ev=stop(collect("gap_ev")), ipa_guarded_direct_ev=stop(collect("direct_gap_ev")),
                  ipa_bse_scissor_ev=stop(collect("bse_shift_ev")), ipa_shg_scissor_ev=stop(collect("shg_shift_ev")),
                  ipa_drude_tensor=stop(plasma))
    is3 = _barray(np.asarray(pbc, bool).sum(1) == 3, measures, xp)
    factor = (1.+is3*(4.*math.pi-1.))/measures
    identity = is3[:, None, None]*_barray(np.eye(3), measures, xp)[None]
    vacuum = _bpair(identity, xp)[:, None]
    pretrain = mode == "pretrain"
    teacher, residual, field = _ipa_amplitudes(rows, params, pooled, size, xp, mixing_rule=mixing_rule)
    D = macro = D_shg = None
    if not pretrain:
        if field_model=="transition":
            if paired is not None or packets is not None:
                raise ValueError("Use the transition kernel with live optical bands")
            D,D_shg=_transition_field(rows,size,field,context,xp)
        else:
            cloud = _ipa_cloud_context(field_model, positions, owner, size, pbc, parallel, measures, xp, sizes=atom_counts)
            D,macro = _ipa_feedback(rows, size, field, xp, cloud=cloud, split=True)
            D_shg=D
    if paired is not None:
        frames,eta,job = paired
        exchange=macro if job["pair_model"] in ("projected","orbital") else D
        if job["pair_model"]=="orbital" and macro is not None:
            exchange=_ipa_pair_exchange(rows,frames,job.get("frozen_rows"),macro,cloud,size,field,xp)
        output.update(_eh_override(rows,frames,channels["bse"],eta,optical,job,size,exchange,xp))
        output["ipa_bse_scissor_ev"] = stop(collect("bse_shift_ev"))
    def blend_values(key, ipa, old):
        i = ("rpa", "bse", "shg").index(key)
        shape = (len(rows),)+(1,)*(ipa.ndim-1)
        return teacher[:, i].reshape(shape)*ipa+residual[:, i].reshape(shape)*old
    microscopic = any("field_alpha" in row for row in rows)
    # A packet is a compression of the bare transition space, so it
    # polarizes the same internal field as the electronic oscillators.
    # Combine both irreducible tensors before one Dyson solve. Other
    # rows retain their reducible background (including metals).
    shared = packets is not None and D is not None and not microscopic
    def material(key, electronic, student):
        if not shared:
            return electronic
        return _packet_select(packets,blend_values(key,electronic,student),electronic,xp)
    def external(key, dressed, student):
        ordinary = blend_values(key,dressed,student)
        return _packet_select(packets,dressed,ordinary,xp) if shared else ordinary
    if not pretrain and "alpha_static" in optical:
        alpha = collect("field_alpha", (3,3), fallback="alpha") if microscopic else collect("alpha", (3,3))
        total = material("rpa",alpha,optical["alpha_static"])
        raw = external("rpa",_ipa_screen_alpha(total,D,xp),optical["alpha_static"])
        use = valid[:, None, None] > 0.
        output["alpha_static"] = xp.where(use, raw, optical["alpha_static"])
        reduced = identity+factor[:, None, None]*raw
        output["static_polarizability_reduced"] = xp.where(use, reduced, optical["static_polarizability_reduced"])
        output["relaxed_polarizability_reduced"] = (
            output["static_polarizability_reduced"]+optical["ionic_polarizability_reduced"])
    for key, grid in channels.items():
        pred = key+"_spectrum"
        if key == "shg":
            inc = collect("shg", (len(grid), 3, 3, 3, 2))/measures[:, None, None, None, None, None]
            use = shg_valid[:, None, None, None, None, None] > 0.
            output["target_shg_ipa"] = stop(inc)
            if not pretrain:
                if microscopic:
                    inc = collect("field_shg", (len(grid),3,3,3,2), fallback="shg")/measures[:,None,None,None,None,None]
                if D is not None and field_model not in ("gaussian_rpa","site_rpa"):
                    if any(row and "lf_in" not in row and "lf_eligible" not in row for row in rows):
                        raise ValueError("SHG field feedback requires electronic tensors at z and 2z")
                    shape = (len(grid), 3, 3, 2)
                    def field(name, harmonic):
                        a = collect(name,shape)
                        if not shared:
                            return a
                        b = _bstack(_packet_rpa(packets,grid,xp,harmonic),-1,xp)
                        return material("rpa",a,b)
                    inc = _ipa_screen_shg(material(key,inc,optical[pred]),
                                          field("lf_in",1),field("lf_out",2),D_shg,xp)
                    value = external(key,inc,optical[pred])
                else:
                    # Some archives use local fields only in their
                    # linear spectra. Their SHG observable is bare IPA.
                    value = blend_values(key,inc,optical[pred])
                output[pred] = xp.where(use,value,optical[pred])
            continue
        use = valid[:, None, None, None, None] > 0.
        def project(name):
            return factor[:, None, None, None, None]*collect(name, (len(grid), 3, 3, 2), fallback=key)
        inc = project(key)
        output["target_"+key+"_ipa"] = stop(xp.where(use, vacuum+inc, xp.zeros_like(inc)))
        if key == "bse" and "bse_observable_spectrum" in optical:
            observed = project("bse_observed")
            output["target_bse_observed_ipa"] = stop(xp.where(use, vacuum+observed, xp.zeros_like(inc)))
        if pretrain:
            continue
        def blend(label, value):
            raw = vacuum+blend_values(key, value, optical[label]-vacuum)
            return xp.where(use, raw, optical[label])
        if key == "bse":
            if paired is not None and paired[2]["pair_model"] in ("ladder","variational","projected","orbital"):
                inc = project("pair_bse")
                if "bse_observable_spectrum" in optical:
                    observed = factor[:,None,None,None,None]*collect(
                        "pair_observed", (len(grid),3,3,2), fallback="bse_observed")
            output[pred] = blend(pred, inc)
            if "bse_observable_spectrum" in optical:
                output["bse_observable_spectrum"] = blend("bse_observable_spectrum", observed)
        else:
            if microscopic:
                inc = project("field_rpa")
            if shared:
                student = optical["rpa_interband_spectrum"]-vacuum
                total = material("rpa",inc,student)
                bare = total/factor[:,None,None,None,None]
                screened = _ipa_mm(total,_ipa_reaction(bare,D,xp),xp)
                value = vacuum+external("rpa",screened,student)
                inter = xp.where(use,value,optical["rpa_interband_spectrum"])
            else:
                if D is not None:
                    inc = _ipa_mm(inc, _ipa_reaction(collect("rpa", (len(grid),3,3,2)), D, xp), xp)
                inter = blend("rpa_interband_spectrum", inc)
            output["rpa_interband_spectrum"] = inter
            total = inter
            if damping is not None:
                drude = _retarded_drude(grid, damping, factor, resolution)
                dd = _bstack(drude, -1, xp)
                total = inter+dd[:, :, None, None, :]*plasma[:, None, :, :, None]
            # The diagonal-velocity Drude term replaces the prior on eligible
            # rows. Adding both would count the same carriers twice.
            output[pred] = xp.where(use, total, optical[pred])
    return output
