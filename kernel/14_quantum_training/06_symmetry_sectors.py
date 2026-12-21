

@functools.lru_cache(maxsize=16)
def _signed_sectors(shells):
    """Reduced channels of H and the sign of matrix transposition.

    Each irrep occurs exactly once for a given ordered pair of radial
    shells. Exchange is a scalar sign in this real convention.
    """
    sectors,T,G = _orbital_cg(shells)
    n = G.shape[-1]
    shell = np.repeat(np.arange(len(shells)),[2*s+1 for s in shells])
    data = {}
    pos = raw = natural = high = 0
    for group,(l,odd,copies) in enumerate(sectors):
        for _ in range(copies):
            P = T[pos:pos+2*l+1]
            i,j = np.divmod(int(np.argmax(abs(P[0]))),n)
            a,b = int(shell[i]),int(shell[j])
            data[a,b,l] = (P,group,raw,None if odd else natural,
                           high if l>=3 and not odd else None)
            raw += 1
            natural += int(not odd)
            high += int(l>=3 and not odd)
            pos += 2*l+1
    out = []
    for (a,b,l),base in data.items():
        if a>b:
            continue
        reverse = data[b,a,l]
        P = base[0]
        Q = reverse[0].reshape(len(P),n,n).transpose(0,2,1).reshape(P.shape)
        sigma = 1 if (P[0]@Q[0])>0 else -1
        if np.max(np.abs(P-sigma*Q))>2.e-13:
            raise ArithmeticError("CG channel has inconsistent transposition")
        out.append((a,b,l,sigma,base,reverse))
    return out


def _signed_feature_frame(tape,xp):
    """Act on a frozen CPU FP64 readout. Native feature algebra precedes the host factorization."""
    head = tape["head"]
    nodes,edge,F,G = tape.pop("tokens")
    shells = head.shells
    xp0 = _ArrayOps(xp,nodes["s"])
    host = _mlx_numpy_of
    z = host(nodes["site_z"]).astype(np.int64).reshape(-1)
    n = len(z)
    onsite = _orbital_blocks(nodes,None,shells,F,G,xp,False)
    out = dict(atoms=n,z=z,onsite=[host(t) for t in onsite])
    if "site_triangle" in nodes:
        out["triangles"] = [host(t) for t in nodes["site_triangle"]]
    r = edge["edge_r"]
    if not len(r):
        return out
    a,b = edge["edge_index"]
    rev = host(edge["edge_rev_index"]).astype(np.int64)
    if np.any(rev<0) or np.any(host(edge["is_onsite_edge"])) or not np.array_equal(rev[rev],np.arange(len(r))):
        raise ValueError("Sector calibration requires paired, non-zero hopping bonds")
    hopping = _orbital_blocks(edge,None,shells,F,G,xp,True)
    x = nodes.get("band_source_s",nodes["s"])
    x = x/xp.sqrt(x.shape[1]+_bsum(x*x,1,xp))[:,None]
    k = head.radial.shape[0]
    radial = _bond_radial_basis(r,head.radius,k,xp)
    chemical = _chemical_hopping({"bond_shell":xp0.eye(head.bond_shell.shape[0])},
        nodes.get("bond_z",nodes["band_site_z"] if "band_site_z" in nodes else nodes["site_z"]),
        a,b,r,_bsum(radial,1,xp),xp)
    out.update(rev=rev,src=host(a),dst=host(b),r=host(radial),site=host(x[a]),
               pair=host(chemical),hopping=[host(t) for t in hopping])
    u = edge["edge_vec"]/r[:,None]
    power = xp.ones_like(r[:,None])
    out["harmonics"] = {}
    for l in range(2*max(shells)+1):
        if l:
            power = (power[:,:,None]*u[:,None,:]).reshape(len(r),-1)
        out["harmonics"][l] = host(power@xp0.const(_orbital_harmonics()[l].reshape(2*l+1,-1)).T)
    if "band_environment_design" in nodes:
        D,v,parts = nodes["band_environment_design"]
        out["multi"] = (host(D),host(v),[(host(s),host(t) if t is not None else None)
                                        for s,t,*_ in parts])
    return out


def _signed_multipoles(frame,shells,P,rows):
    """Resolve the O(2) multiplicity in each real O(3) block.

    A latitude m within one l uses a *single* reduced vector, shared
    between its cosine and sine. This is an orthogonal change of weight
    coordinates, with no discarded angular information.
    """
    D,radial,pairs = frame["multi"]
    D = D[rows]
    n,d,_ = D.shape
    for table,(real,imag) in zip(_environment_table(shells),pairs):
        _,A,B,count,start,stop = table
        cross = A@P.T
        axis = cross[:,np.argmax(np.sum(cross*cross,0))]
        norm = np.linalg.norm(axis)
        if norm<1.e-10:
            continue
        axis = axis/norm
        if np.max(np.abs(cross-np.outer(axis,axis@cross)))>1.e-10:
            raise ArithmeticError("A magnetic component has more than one reduced channel")
        def rotate(A):
            v = (axis@A).reshape(d,d)
            return (D@v@D.transpose(0,2,1)).reshape(n,d*d)@P.T
        yield start,stop,axis,radial,real,rotate(A),imag,(None if B is None else rotate(B))


def _signed_local_design(frame,head,delta,a,b,l,channel,rows):
    P,group,slot,_,high = channel
    n = frame["atoms"]
    z = frame["z"]
    d = 2*l+1
    yield frame["onsite"][group][rows],delta["onsite"][0,slot]
    if "triangles" in frame:
        v = frame["triangles"][group][rows]
        yield v,delta["site_triangle"][slot,:v.shape[-1]]
    if a==b and l==0:
        unit = math.sqrt(2*head.shells[a]+1)
        yield np.full((len(rows),1,1),unit),delta["shell_energy"][a:a+1]
        yield unit*np.eye(119)[z[rows],None,:],delta["species_energy"][:,a]
    if "src" not in frame:
        return
    src,dst = frame["src"],frame["dst"]
    def reduce(H,idx=None):
        if idx is None:
            t = np.zeros((n,d,H.shape[-1]))
            np.add.at(t,src,H)
            return t[rows]
        # Store the species actually present. The original parameter
        # axis stays 119-wide and unseen elements remain unchanged.
        active,lookup = np.unique(idx,return_inverse=True)
        e = np.full(n,-1)
        e[rows] = np.arange(len(rows))
        live = e[src]>=0
        t = np.zeros((len(rows),len(active),d,H.shape[-1]))
        np.add.at(t,(e[src[live]].astype(np.int64),lookup.reshape(-1)[live]),H[live])
        return t.transpose(0,2,1,3),active
    R = frame["r"]
    y = frame["harmonics"][l][:,:,None]
    if a==b and l==0:
        x,live = reduce(unit*R[:,None,:],z[dst])
        yield x,(delta["environment_shift"][:,:,a],live,None)
    if high is not None:
        yield reduce(.25*y*R[:,None,:]),delta["crystal_field"][:,high]
    if a==b and "ligand_field" in delta:
        index = 0
        for rank,(ids,blocks) in _band_ligand_axes(head.shells).items():
            for part in blocks:
                if rank==l:
                    coeff = np.sum(P*part)/d
                    if abs(coeff)>1.e-10:
                        x,live = reduce(.25*coeff*y*R[:,None,:],z[src])
                        yield x,(delta["ligand_field"][:,:,index],live,None)
                index += 1


def _signed_bond_design(frame,head,delta,l,channel,rows):
    P,group,slot,natural,_ = channel
    d = 2*l+1
    yield frame["hopping"][group][rows],delta["hopping"][0,slot]
    if natural is not None:
        Y,R = frame["harmonics"][l][rows],frame["r"][rows]
        t = Y[:,:,None]*R[:,None,:]
        yield t,delta["radial"][:,natural]
        chem = delta["radial_chem"].reshape(len(frame["site"][0]),R.shape[1],-1)
        yield t[:,:,None,:]*frame["site"][rows,None,:,None],chem[:,:,natural]
        yield Y[:,:,None]*frame["pair"][rows,None,:],delta["bond_shell"][:,natural]
    if "multi" in frame:
        for i,j,axis,R,r,A,t,B in _signed_multipoles(frame,head.shells,P,rows):
            X = r[rows,None,:]*A[:,:,None]
            if t is not None:
                X += t[rows,None,:]*B[:,:,None]
            yield R[rows,None,:,None]*X[:,:,None,:],(delta["multicentre"][:,i:j],axis)


def _signed_accumulate(v,x):
    if isinstance(v,tuple) and len(v)==3:
        y,ids,_ = v
        y[ids] += x.reshape(len(ids),-1)
    elif isinstance(v,tuple):
        y,u = v
        y += (x.reshape(-1,1)*u[None]).reshape(y.shape)
    else:
        v += x.reshape(v.shape)


def _signed_chart(frame,head,delta,local,a,b,l,sign,base,other,rows):
    if local:
        if a==b:
            return _signed_local_design(frame,head,delta,a,b,l,base,rows)
        def cross():
            for x,v in _signed_local_design(frame,head,delta,a,b,l,base,rows):
                yield .5*x,v
            for x,v in _signed_local_design(frame,head,delta,b,a,l,other,rows):
                yield (.5*sign)*x,v
        return cross()
    def build():
        left = _signed_bond_design(frame,head,delta,l,base,rows)
        right = _signed_bond_design(frame,head,delta,l,other,frame["rev"][rows])
        if a==b:
            for (x,v),(y,_) in zip(left,right,strict=True):
                yield .5*(x+sign*y),v
        else:
            for x,v in left:
                yield .5*x,v
            for y,v in right:
                yield (.5*sign)*y,v
    return build()


def _signed_least_squares(chart,rows,Y,weight,penalty,conditioning,workspace):
    """Factor the smaller of the two regularized Gram matrices.

    Row panels for a tall problem, feature panels for a wide one. A
    Cholesky solve on fixed host doubles is shared by both backends.
    No forward tape or trainable optimizer state enters this solve.
    """
    from scipy.linalg import cho_factor,cho_solve
    from scipy.linalg.blas import dsyrk
    def panels(ix):
        for v,w in chart(rows[ix]):
            yield v.reshape(len(v)*d,-1),w
    M,d = Y.size,Y.shape[1]
    size = [x.shape[1] for x,_ in panels(slice(None,1))]
    P = sum(size)
    q = min(P,M)
    norm = np.repeat(weight,d)
    b = Y.ravel()*norm
    dual = M<P
    # Bound the dense least-squares workspace. The orbital graph and
    # shared design factors precede and outlive each individual solve.
    base = 8*q*q
    width = max(size)
    step = min(len(rows),(workspace-base)//(8*d*(2*P+5*width)))
    if step<1 or (dual and 40*M*width+base>workspace):
        raise MemoryError("Sector system exceeds workspace_mib. Use matrix-free CGLS or a larger factorization budget")
    G = np.zeros((q,q),order="F")
    def columns():
        i=0
        for v,w in panels(slice(None)):
            x = (v.T*norm[None,:]).T
            r = np.einsum('ij,ij->j',x,x)
            s = np.maximum(r,1.e-4)**(-.5*conditioning)
            x *= s
            yield x,w,s,slice(i,i+len(s))
            i += len(s)
    def pieces():
        for start in range(0,len(rows),step):
            ix = slice(start,start+step)
            obs = slice(start*d,(start+step)*d)
            v = np.empty((len(rows[ix])*d,P))
            i = 0
            for x,_ in panels(ix):
                v[:,i:i+x.shape[1]] = x
                i += x.shape[1]
            v *= norm[obs,None]
            yield v,obs
    source = np.zeros(P)
    if dual:
        scratch = base+40*M*width
        for x,w,s,ix in columns():
            G = dsyrk(1.,np.asfortranarray(x),beta=1.,c=G,overwrite_c=True)
            del x
    else:
        scratch = base+8*step*d*(2*P+5*width)
        for x,obs in pieces():
            source += x.T@b[obs]
            G = dsyrk(1.,x.T,beta=1.,c=G,overwrite_c=True)
            del x
        scale = np.maximum(G.diagonal(),1.e-4)**(-.5*conditioning)
        G *= scale[:,None]
        G *= scale[None,:]
    G.flat[::q+1] += penalty
    chol = cho_factor(G,overwrite_a=True,check_finite=False)
    def solve(x):
        return cho_solve(chol,x,check_finite=False)
    u = solve(b if dual else scale*source)
    z = np.zeros(P) if dual else u
    y = np.zeros_like(b)
    grad = np.zeros_like(z)
    # Compute the residual using the rectangular operator itself. One
    # correction also handles cancellation in ill-conditioned dual solves.
    for iteration in range(2):
        if dual:
            for x,w,s,ix in columns():
                z[ix] += x.T@u
                y += x@z[ix]
                del x
            if iteration==0:
                u = solve(b-y-penalty*u)
                y.fill(0.)
        else:
            grad.fill(0.)
            for x,obs in pieces():
                y[obs] = x@(z*scale)
                grad += x.T@(b[obs]-y[obs])
            grad = grad*scale-penalty*z
            if iteration==0:
                z += solve(grad)
    if dual:
        e = b-y
        for x,w,s,ix in columns():
            grad[ix] = x.T@e-penalty*z[ix]
            _signed_accumulate(w,s*z[ix])
            del x
    else:
        start=0
        for x,w in panels(slice(None,1)):
            ix = slice(start,start+x.shape[1])
            _signed_accumulate(w,scale[ix]*z[ix])
            start=ix.stop
    return (y/norm).reshape(Y.shape),float(z@z),float(grad@grad),int(scratch)


def _band_sector_fit(problem,tape,xp,penalty,conditioning,workspace):
    """Fully observed shell blocks decouple into small, independent ridge solves.

    The training objective uses the physical Frobenius metric in each
    shell pair. Do not use it on incomplete m components, or on spinor
    channels. No model state is changed until the full output is checked.
    """
    if penalty<1.e-10 or penalty>1.e4:
        raise ValueError("Use 1e-10 <= regularization <= 1e4 for sector factorization")
    head = tape["head"]
    if head.soc or not head.orthogonal or any(not t.requires_grad for t in head.parameters()):
        raise ValueError("Select all trainable terms of a spinless orthogonal band head")
    start,unpack,assemble,_,target,info = problem
    op = _ArrayOps(xp,start)
    reference = _mlx_numpy_of(target)
    eps = reference-_mlx_numpy_of(assemble(start))
    delta = {k:np.zeros_like(_mlx_numpy_of(v)) for k,v in unpack(start).items()}
    d = sum(2*l+1 for l in head.shells)
    pairs = np.repeat(np.arange(len(head.shells)),[2*l+1 for l in head.shells])
    frame = _signed_feature_frame(tape,xp)
    n = frame["atoms"]
    count = n+len(frame.get("rev",()))
    idx = tape["indices"]//2
    if len(np.unique(idx))!=len(idx):
        raise ValueError("Repeated H(i,j,R) observation in one structure")
    residual = np.zeros((count,d*d))
    residual.ravel()[idx] = eps
    observed = np.zeros_like(residual,dtype=bool)
    observed.ravel()[idx] = True
    predicted = np.zeros_like(residual)
    g2 = s2 = work = 0.
    solves = 0
    for a,b,l,sigma,channel,other in _signed_sectors(head.shells):
        P = channel[0]
        revP = P.reshape(-1,d,d).transpose(0,2,1).reshape(P.shape)
        ab = ((pairs[:,None]==a)&(pairs[None,:]==b))
        def complete(bits):
            x = observed[:,bits.ravel()]
            if np.any(x!=x[:,:1]):
                raise ValueError("Provide entire observed shell pairs or use matrix-free CGLS for partial masks")
            return x[:,0]
        left,right = complete(ab),complete(ab.T)
        for site in (True,False):
            if site and a==b and sigma<0:
                continue
            if not site and "rev" not in frame:
                continue
            offset = 0 if site else n
            conjugate = np.arange(n) if site else frame["rev"]
            direct = np.arange(len(conjugate))
            plus,minus = left[offset+direct],right[offset+conjugate]
            if a==b:
                minus = minus&(direct!=conjugate)
            active = plus|minus
            if a==b:
                active &= direct<=conjugate
            rows = np.flatnonzero(active)
            if not len(rows):
                continue
            loc,remote = rows+offset,conjugate[rows]+offset
            num = plus[rows].astype(np.float64)+minus[rows]
            Y = (residual[loc]@P.T+(residual[remote]@revP.T)*minus[rows,None])/num[:,None]
            root = np.sqrt(num)
            def chart(ids):
                return _signed_chart(frame,head,delta,site,a,b,l,sigma,channel,other,ids)
            answer,c,e,scratch = _signed_least_squares(chart,rows,Y,root,penalty,conditioning,workspace)
            g2 += e
            s2 += c
            work = max(work,scratch)
            solves += 1
            predicted[loc] += answer@P
            if a!=b or not site:
                predicted[remote] += answer@revP
    candidate = start+op.const(np.concatenate([delta[k].ravel() for k in unpack(start)]))
    diff = reference-_mlx_numpy_of(assemble(candidate))
    mismatch = float(np.max(abs(eps-diff-predicted.ravel()[idx])))
    if not np.isfinite(mismatch) or mismatch>1.e-9*max(1.,np.max(abs(eps))):
        raise ArithmeticError(f"Invalid signed-block reconstruction defect {mismatch}. Model unchanged.")
    stats = dict(info,before=.5*float(eps@eps),after=.5*float(diff@diff),regularization=penalty,
                 update_penalty=.5*penalty*s2,gradient_norm=math.sqrt(g2),iterations=1,
                 solver="sectors",systems=solves,reconstruction=mismatch,scratch_bytes=int(work))
    return candidate,stats


def _band_ensemble_optimize(problem,xp,steps,history,width_ev,penalty,conditioning):
    """Optimize one fixed-feature chart. Only parameter vectors cross the
    engine boundary in the solve. No dense Jacobian or normal equations.
    """
    start,unpack,assemble,spectral,target,info = problem
    op = _ArrayOps(xp,start)
    signed = spectral is None
    if xp is torch:
        origin,fn = torch.func.vjp(assemble,start)
        def pull(x):
            return fn(x)[0]
        def value_grad(x):
            leaf = x.detach().requires_grad_(True)
            value = spectral(leaf,width_ev)
            return value.detach(),torch.autograd.grad(value,leaf)[0]
    else:
        origin = assemble(start)
        def pull(x):
            return mx.vjp(assemble,[start],[x])[1][0]
        if not signed:
            value_grad = mx.value_and_grad(lambda x:spectral(x,width_ev))
    # Mixed trainable and frozen orbitals give an affine map in general.
    # A constant term belongs in the initial residual but never in A @ v.
    shift = assemble(start*0.)
    if xp is mx:
        mx.eval(shift,origin,target)
    scale = xp.ones_like(start)
    if conditioning:
        rng = np.random.default_rng(19)
        diag = xp.zeros_like(start)
        for i in range(24):
            probe = op.const(rng.standard_normal(origin.shape))
            bar = pull(probe if signed else probe*target)
            diag = diag+bar*bar
            if xp is mx and i%4==3:
                mx.eval(diag)
        # The sketch fixes units of the parameter increment. A threshold
        # on unobserved directions affects the metric, never the labels.
        scale = op.floor(diag/24.,1.e-4 if signed else 2.5e-6)**(-.5*conditioning)
    def forward(x):
        return assemble(scale*x)-shift
    def dot(x):
        return xp.sum(x*x)
    def score(x):
        return .5*dot(x-target) if signed else spectral(x,width_ev)
    before = float(score(origin).item())
    result = dict(info,before=before,regularization=float(penalty))
    if not math.isfinite(before):
        raise FloatingPointError("Non-finite initial band objective")
    if signed:
        # Damped CGLS, directly on the CSR observation operator. Retain
        # the full real/imaginary two-component mask for spinors.
        residual = origin-target
        x = xp.zeros_like(start)
        grad = scale*pull(residual)
        direction = -grad
        norm = float(dot(grad).item())
        stop = max(1.e-30,1.e-26*norm)
        n = 0
        for j in range(steps):
            if norm<=stop:
                break
            image = forward(direction)
            denominator = float((dot(image)+penalty*dot(direction)).item())
            if not math.isfinite(denominator) or denominator<=0.:
                raise FloatingPointError("Degenerate signed-H search direction")
            alpha = norm/denominator
            x = x+alpha*direction
            residual = residual+alpha*image
            grad = scale*pull(residual)+penalty*x
            new = float(dot(grad).item())
            direction = -grad+(new/norm)*direction
            norm = new
            n = j+1
        result.update(iterations=n,solver="cgls",gradient_norm=math.sqrt(norm))
    else:
        from scipy.optimize import minimize
        def fun(u):
            d = op.const(u)
            value,g = value_grad(origin+forward(d))
            grad = pull(g)*scale+penalty*d
            norm = float(value.item())+.5*penalty*float(u@u)
            bar = _mlx_numpy_of(grad)
            if not math.isfinite(norm) or not np.isfinite(bar).all():
                raise FloatingPointError("Non-finite spectral search direction")
            return norm,bar
        answer = minimize(fun,np.zeros(len(start)),jac=True,method="L-BFGS-B",
                          options=dict(maxiter=steps,maxcor=history,ftol=1.e-16,gtol=1.e-13))
        x = op.const(answer.x)
        result.update(iterations=int(answer.nit),evaluations=int(answer.nfev),solver="lbfgs",
                      message=str(answer.message),gradient_norm=float(np.linalg.norm(answer.jac)))
    candidate = start+scale*x
    after = float(score(assemble(candidate)).item())
    if not math.isfinite(after) or not math.isfinite(result["gradient_norm"]):
        raise FloatingPointError("Non-finite fitted Hamiltonian")
    result.update(after=after,update_penalty=.5*penalty*float(dot(x).item()))
    return candidate,result


def refine_band_ensemble(model,batch,*,engine=None,objective="levels",steps=400,history_size=28,
                         robust_ev=.12,regularization=None,conditioning=.57,workspace_mib=512,symmetry=True,solver=None):
    """Refine an orthonormal, fixed-feature band readout on *training* rows.

    'levels' requires a warm start and uses only energy observations in
    a common energy gauge, with equal mass per structure. 'blocks' needs
    signed H(i,j,R) observations with a common orbital frame and solves a
    ridge problem in that basis. Its target contains no optical labels.
    For spinless blocks with complete observed shell pairs, solver='sectors'
    solves the ridge system directly. It uses the selected engine for
    features and reconstruction, and shared FP64 host factorization.
    Conditioning then acts within each symmetry sector. workspace_mib
    bounds the estimated factorization scratch separately from the
    features and outputs. Leave solver=None for matrix-free CGLS on
    large or partially observed problems.
    Provide a CPU FP64 model and batch in eval mode, with just the band
    and ground sockets active (also spin for magnetic systems). Only
    trainable orbital parameters change. Use between training stages,
    before creating the next optimizer. No files are written.
    """
    backend = engine or compute_engine()
    if backend not in ("torch","mlx") or (backend=="mlx" and not _mlx_is_available()):
        raise ValueError("Select an available Torch or MLX engine")
    if (model.training or "band_hamiltonian" not in model.active_sockets
            or {"linear_optics_rpa","exciton_bse","nonlinear_shg","epc_socket"}.intersection(model.active_sockets)):
        raise ValueError("A fixed-feature fit needs model.eval() with the band socket and no spectral/EPC jobs")
    head = model.socket_modules["band_hamiltonian"]
    if not head.orthogonal:
        raise ValueError("Use joint training for a variable overlap operator")
    if any(v.device.type!="cpu" or v.dtype!=torch.float64 for v in (batch.positions,head.onsite)):
        raise ValueError("Refine with a CPU FP64 model and batch")
    if objective not in ("levels","blocks") or not isinstance(symmetry,bool):
        raise ValueError("Choose levels or blocks and a boolean symmetry flag")
    for x in (steps,history_size):
        if isinstance(x,bool) or not isinstance(x,(int,np.integer)) or x<1:
            raise ValueError("steps and history_size must be positive integers")
    signed = objective=="blocks"
    if regularization is None:
        regularization = 4.e-6 if signed else 1.e-5
    if (not all(math.isfinite(x) for x in (conditioning,regularization,robust_ev,workspace_mib))
            or not 0.<=conditioning<=1. or robust_ev<=0. or regularization<0. or workspace_mib<=0.):
        raise ValueError("Expected positive energy and memory scales, nonnegative ridge and conditioning in [0,1]")
    if not signed and not any(bool(p.detach().count_nonzero()) for p in head.parameters()):
        raise ValueError("Run the orbital warm-up before optimizing eigenvalues")
    memory = int(workspace_mib*2**20)
    xp = torch if backend=="torch" else mx
    with compute_engine_scope(backend), torch.enable_grad(), (
            nullcontext() if xp is torch else MLXEngine._Scope(mx.cpu)):
        if solver not in (None,"sectors") or (solver is not None and not signed):
            raise ValueError("Select solver='sectors' only for signed blocks")
        sector = {} if solver=="sectors" else None
        problem = _band_calibration_map(model,batch,backend,signed,symmetry,memory,sector)
        if sector is not None:
            solution,report = _band_sector_fit(problem,sector,xp,regularization,conditioning,memory)
        else:
            solution,report = _band_ensemble_optimize(problem,xp,int(steps),int(history_size),
                                                      robust_ev,regularization,conditioning)
        err = 0.
        if not signed and report["sampled_k"]>report["matrices"]:
            del problem
            problem = _band_calibration_map(model,batch,backend,False,False,memory)
            reference,_,assemble,loss,_,_ = problem
            for key,v in (("before",reference),("after",solution)):
                score = float(loss(assemble(v),robust_ev).item())
                err = max(err,abs(score-report[key]))
                if not math.isclose(score,report[key],rel_tol=1.e-10,abs_tol=1.e-11):
                    raise ArithmeticError("Star reduction changed the level fit. Retry with symmetry=False. Weights unchanged.")
                report[key] = score
        updates = {k:torch.from_numpy(_mlx_numpy_of(t).copy()) for k,t in problem[1](solution).items()}
        if not all(torch.isfinite(t).all() for t in updates.values()):
            raise FloatingPointError("Non-finite orbital parameters. Weights unchanged.")
        moved = report["after"]+report["update_penalty"]<report["before"]
        if moved:
            with torch.no_grad():
                for k,p in head.named_parameters():
                    if k in updates:
                        p.copy_(updates[k])
        report.update(engine=backend,objective=objective,star_error=err,updated=moved,
                      final=report["after"] if moved else report["before"])
        return report
