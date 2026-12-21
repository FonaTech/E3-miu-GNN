

class _CoupledCurvature:
    """Second variation of the implemented zero-field energy at a frozen geometry.

    QEq and induced moments are nested solves, in general not a joint stationary
    point. Differentiate the constrained charge solve *and* the polarization
    solve. For A x = b this includes dx = A^{-1}(db - dA x). A single Schur
    subtraction treating the downstream energy as stationary in q is incorrect.
    AD acts on HVP tiles. No full supercell displacement Hessian is stored.
    """
    def __init__(self,model,batch,xp,*,response=True,mechanical=False,terms=None):
        self.xp,self.batch = xp,batch
        self.model = _coupled_view(model)
        self.response = bool(response)
        self.terms = dict(terms or {})
        self.n = len(batch.positions)
        self.mechanical = mechanical
        self.geometry = PeriodicGeometry.from_batch(batch)
        self.axes = _mlx_numpy_of(self.geometry.periodic_axes)[0]
        L = _mlx_numpy_of(self.geometry.cell)[0]
        self.periodic = L[self.axes]
        self.modes = (np.asarray(_periodic_mandel_basis(self.periodic)) if mechanical and self.axes.any()
                      else np.empty((0,3,3)))
        self.size = self.n*3+len(self.modes)
        self.grad = None
        if xp is torch:
            self.model = _exact_norm_view(self.model)
            self.zero = batch.positions.new_zeros(self.size,requires_grad=True)
        else:
            engine = MLXEngine(self.model)
            self.params = engine.sync_weights(self.model)
            opt = engine._options(self.model,dict(training=False,compute_forces=False,compute_stress=mechanical,
                compute_dipole=False,compute_bec=False,compute_polarizability=False,compute_effective_field=False,
                use_response_terms=self.response,**self.terms))
            x,kind,flags,req = engine._prepare_inputs(batch,opt,mx.float64,torch.float64,self.model)
            self.x = x
            self.evaluation = _MLXEvaluation(engine,x,kind,flags,req,None,
                engine.d4 if flags.use_dispersion else None,allow_host_sync=False)
            self.spins = x.spins if x.spins is not None else mx.zeros_like(x.pos)
            self.zero = mx.zeros((self.size,),dtype=mx.float64)
            self.vmap = not (flags.use_dispersion and not self.axes.any())
        self.ops = _ArrayOps(xp,self.zero)
        self.basis = self.ops.const(self.modes) if len(self.modes) else None

    def energy(self,x):
        displ = x[:3*self.n].reshape(self.n,3)
        strain = None
        if len(self.modes):
            eps = self.ops.sum(x[3*self.n:,None,None]*self.basis,0)
            # The 2-jet of F=sqrt(I+2E) includes the geometric prestress.
            strain = (eps-.5*(eps@eps))[None]
        if self.xp is torch:
            g = copy.copy(self.batch)
            g.positions = self.batch.positions+displ
            if strain is not None:
                F = self.ops.eye(3)+strain[0]
                g.positions = g.positions@F.T
                g.cell = (self.batch.cell.reshape(3,3)@F.T).reshape_as(self.batch.cell)
                g.shifts = self.batch.shifts@F.T
            with compute_engine_scope("torch"):
                o = self.model(g,training=False,use_response_terms=self.response,
                       compute_dipole=False,compute_forces=False,compute_effective_field=False,
                       compute_polarizability=False,**self.terms)
            return o["energy"].sum()+x.sum()*0.
        o = self.evaluation._terms(self.params,self.x,"main",self.x.pos+displ,strain,
                                   self.spins,self.x.field,observables=False)
        return mx.sum(o["energy"])

    def gradient(self):
        if self.grad is None:
            if self.xp is torch:
                self.grad = torch.autograd.grad(self.energy(self.zero),self.zero,create_graph=True)[0]
            else:
                self.grad = mx.grad(self.energy)
        return self.grad if self.xp is torch else self.grad(self.zero)

    def hvp(self,block,*,create_graph=False):
        if self.xp is torch:
            grad = self.gradient()
            if not grad.requires_grad:
                return torch.zeros_like(block)
            # A matrix batch of cotangents shares one potential and factorization.
            def solve(w,batched=False):
                v = torch.autograd.grad(grad,self.zero,w,retain_graph=True,create_graph=create_graph,
                                      allow_unused=True,is_grads_batched=batched)[0]
                return torch.zeros_like(w) if v is None else v
            if len(block)>1 and self.zero.device.type!="mps":
                return solve(block,True)
            return torch.stack([solve(w) for w in block])
        if self.grad is None:
            self.grad = mx.grad(self.energy)
        def solve(w):
            return mx.vjp(self.grad,[self.zero],[w])[1][0]
        return _mlx_curvature_map(solve)(block) if self.vmap else mx.stack([solve(v) for v in block])

    def columns(self,start,stop,*,tile=6):
        """Hessian rows in coordinate order, converted only for the host Schur solve."""
        parts = []
        for k in range(start,stop,tile):
            m = min(stop-k,tile)
            w = np.zeros((m,self.size))
            w[:,k:k+m] = np.eye(m)
            parts.append(_mlx_numpy_of(self.hvp(self.ops.const(w))))
        return np.concatenate(parts)

    def matvec(self,q,offsets,masses,vectors,*,create_graph=False,real_input=False):
        """B(q)^† H B(q) / Nc. vectors is a tile [nvec,3N,Re/Im]."""
        op,xp = self.ops,self.xp
        turns = np.asarray(q).reshape(3)*2.
        if np.array_equal(turns,np.rint(turns)):
            phase = _bpair(op.const(1-2*((offsets@turns.astype(np.int64))%2)),xp)
        else:
            phase = _band_phase(np.asarray(q).reshape(1,3),offsets,self.zero,xp)[0]
        root = op.const(1./np.repeat(np.sqrt(masses),3))
        rows = _bmul(phase[None,:,None,:],vectors[:,None]*root[None,None,:,None],xp)
        real = self.hvp(rows[...,0].reshape(len(rows),-1),create_graph=create_graph)
        if real_input and np.all(2.*np.asarray(q)==np.rint(2.*np.asarray(q))):
            imag = xp.zeros_like(real)
        else:
            imag = self.hvp(rows[...,1].reshape(len(rows),-1),create_graph=create_graph)
        columns = op.stack((real,imag),-1).reshape(*rows.shape)
        bar = op.stack((phase[:,0],-phase[:,1]),-1)
        return op.sum(_bmul(bar[None,:,None,:],columns,xp),1)*root[None,:,None]/len(offsets)


def _longitudinal_gamma(masses, born, dielectric, volume, direction, xp):
    """3D open circuit minus short circuit, with Cartesian propagation direction.

    This *boundary condition* is only defined at Gamma. Never add an Ewald
    sum to an already coupled finite-q energy Hessian.
    """
    a = _ArrayOps(xp,born)
    if not math.isfinite(volume) or volume<=0.:
        raise ValueError("Longitudinal correction requires positive volume")
    n = np.asarray(direction,dtype=np.float64).reshape(3)
    if not np.isfinite(n).all() or np.linalg.norm(n)==0.:
        raise ValueError("A nonzero Cartesian Gamma direction is required")
    n = a.const(n/np.linalg.norm(n))
    Z = born-a.sum(born,0)[None]/len(masses)
    f = (a.sum(n[None,:,None]*Z,1)/a.const(np.sqrt(masses))[:,None]).reshape(-1)
    rho = n@dielectric@n
    if not float(_mlx_numpy_of(rho))>0.:
        raise ValueError("Nonpositive longitudinal permittivity")
    return _bpair((4.*math.pi*COULOMB_EV_ANGSTROM/volume)*f[:,None]*f[None,:]/rho,xp)


class CoupledForceConstants:
    """Finite-cell Hessian of the complete energy, including constrained charge response.

    This complements the fast image-resolved *short-range* IFC generator.
    Boundary and composition are explicit: use the same supercell for an
    independent displacement comparison. No special-point interpolation and
    no implicit addition of a second polar term. Frozen parameter snapshot.
    """
    @_exact_precision_scope
    @torch.enable_grad()
    def __init__(self,model,batch,*,engine=None,workspace_mib=512,response=True,terms=None):
        _require_curvature_cutoff(model.cfg,"coupled force constants")
        if _batch_num_graphs(batch)!=1:
            raise ValueError("Coupled IFCs need one primitive cell")
        self.backend = engine or compute_engine()
        if self.backend not in ("torch","mlx"):
            raise ValueError("Use torch or mlx for coupled IFCs")
        self.xp = torch if self.backend=="torch" else mx
        self.model,self.graph = _elastic_precision_view(model,batch.clone().detach().cpu())
        self.response = bool(response)
        self.terms = dict(terms or {})
        if not self.terms.keys() <= {"use_"+k+"_terms" for k in ("dispersion","spin","domain","polarization")}:
            raise ValueError("Unsupported overrides in a curvature query")
        self.n = len(batch.positions)
        self.pbc = _mlx_numpy_of(batch.pbc).reshape(3).astype(bool)
        if not math.isfinite(workspace_mib) or workspace_mib<=0. or not self.n:
            raise ValueError("Positive workspace and at least one atom are required")
        # Budget the explicit charge/dipole matrices, before allocating images.
        # Backend AD overhead is not a part of this bound.
        self.budget = int(workspace_mib*2**20)
        dense = self.response and (model.cfg.enable_deq or model.cfg.enable_qeq or model.cfg.enable_pme)
        self.max_cells = int(math.sqrt(self.budget/(8*12))//self.n) if dense else self.budget//(8*24*self.n)
        self._cache = None
        self._stamp = self._state()

    def _state(self):
        return tuple((id(v),v._version) for v in self.model.parameters())

    def _cell(self,q,repeats=None,*,mechanical=False):
        if self._stamp!=self._state():
            raise RuntimeError("The model changed after constructing the curvature operator")
        if self.max_cells<1:
            raise MemoryError("Primitive response matrices exceed workspace_mib")
        U,offset = _bloch_quotient(q,self.pbc,repeats,max_cells=self.max_cells)
        key = U.tobytes(),offset.tobytes(),mechanical
        if self._cache is None or self._cache[0]!=key:
            image = _coupled_image(self.model,self.graph,U,offset)
            self._cache = key,_CoupledCurvature(self.model,image,self.xp,response=self.response,mechanical=mechanical,terms=self.terms)
        return self._cache[1],offset

    def _mass(self,masses):
        m = np.asarray(masses,np.float64)
        if m.shape!=(self.n,) or not np.all(np.isfinite(m)&(m>0.)):
            raise ValueError("Need a positive finite mass per primitive site")
        return m

    @_exact_precision_scope
    @torch.enable_grad()
    def dynamical_matvec(self,q,mode,masses,*,repeats=None,create_graph=False):
        masses = self._mass(masses)
        tape,offset = self._cell(q,repeats)
        op = tape.ops
        if torch.is_tensor(mode) and mode.is_complex():
            mode = torch.view_as_real(mode.resolve_conj())
        elif isinstance(mode,np.ndarray) and np.iscomplexobj(mode):
            mode = np.stack([mode.real,mode.imag],-1)
        u = op.const(mode)
        if tuple(u.shape) not in ((self.n,3),(self.n,3,2)):
            raise ValueError("Expected mass-weighted mode [N,3] with optional final Re/Im")
        real = u.ndim==2
        if real:
            u = _bpair(u,self.xp)
        v = tape.matvec(q,offset,masses,u.reshape(1,3*self.n,2),create_graph=create_graph,real_input=real)
        return v.reshape(self.n,3,2)

    @_exact_precision_scope
    @torch.enable_grad()
    def dynamical_matrix(self,q,masses,*,repeats=None,direction=None,born=None,dielectric=None,tile=6,
                         create_graph=False):
        """Mass-weighted [3N,3N,2]. direction selects an insulating longitudinal Γ limit."""
        masses = self._mass(masses)
        tape,offset = self._cell(q,repeats)
        op,xp,size = tape.ops,self.xp,3*self.n
        if not isinstance(tile,int) or tile<=0 or 16*size*size>self.budget:
            raise ValueError("Use a positive tile and sufficient workspace or use dynamical_matvec")
        rows = []
        for j in range(0,size,tile):
            n = min(tile,size-j)
            w = np.zeros((n,size))
            w[:,j:j+n] = np.eye(n)
            v = tape.matvec(q,offset,masses,_bpair(op.const(w),xp),create_graph=create_graph,real_input=True)
            if xp is not torch:
                mx.eval(v)
            rows.append(v)
        y = xp.swapaxes(op.concat(rows),0,1)
        out = .5*(y+_bdagger(y,xp))
        if direction is not None:
            if not self.pbc.all() or np.any(np.asarray(q)!=0.) or not self.response:
                raise ValueError("LO boundary correction is only valid at short-circuit bulk Gamma")
            if (born is None)!=(dielectric is None):
                raise ValueError("Provide both Born charges and dielectric tensor, or neither")
            if born is None:
                field = _mlx_numpy_of(_batch_field(self.graph,1))
                if np.max(np.abs(field))>0.:
                    raise ValueError("Computing a Born boundary term requires zero external field")
                with torch.no_grad(),compute_engine_scope(self.backend):
                    result = _coupled_view(self.model)(self.graph.clone().to(next(self.model.parameters()).device),
                        training=False,compute_forces=False,compute_bec=True,compute_effective_field=False,
                        compute_polarizability=True,compute_dipole=False,**self.terms)
                scale = float(self.model.cfg.field_scale)
                if not scale>0.:
                    raise ValueError("A positive field_scale is required")
                born = _mlx_numpy_of(result["bec"])/scale
                af = ALPHA_VOLUME_TO_EV_PER_FIELD2 if self.model.cfg.polarizability_unit.lower()=="angstrom3" else 1.
                alpha = _mlx_numpy_of(result["polarizability"][0])*(af/ALPHA_VOLUME_TO_EV_PER_FIELD2)/scale**2
                dielectric = np.eye(3)+4.*math.pi*alpha/self.volume
            out = out+_longitudinal_gamma(masses,op.const(born),op.const(dielectric),self.volume,direction,xp)
        elif born is not None or dielectric is not None:
            raise ValueError("Specify a longitudinal Gamma direction to apply macroscopic data")
        return out

    @property
    def volume(self):
        return float(abs(np.linalg.det(_mlx_numpy_of(self.graph.cell).reshape(3,3))))


    @_exact_precision_scope
    @torch.enable_grad()
    def elasticity(self, *, ions="clamped", force_tol=1.e-3, dense_atoms=4, rtol=1.e-9, max_iter=256):
        """Green-strain Hessian of the active energy per reference measure.

        The converged internal-state Schur complement describes a *local
        minimum*. It is undefined at an unstable saddle or a nonstationary
        geometry. Do not silently substitute a clamped coefficient.
        """
        if ions not in ("clamped","relaxed") or not (math.isfinite(force_tol) and force_tol>=0.):
            raise ValueError("Select fixed or relaxed ions with a nonnegative finite force tolerance")
        tape,_ = self._cell([0.,0.,0.],mechanical=True)
        if not len(tape.modes):
            return dict(elastic_tensor=np.zeros((3,)*4),mandel=np.empty((0,0)),solver="nonperiodic")
        n = 3*self.n
        measure = float(np.sqrt(np.linalg.det(tape.periodic@tape.periodic.T)))
        raw = tape.columns(n,tape.size)
        fmax = np.linalg.norm(_mlx_numpy_of(tape.gradient())[:n].reshape(-1,3),axis=1).max()
        relaxed = ions=="relaxed"
        delta = np.zeros_like(raw[:,n:])
        status = dict(solver="fixed",iterations=0,residual=0.)
        if relaxed and self.n>1:
            if fmax>force_tol:
                raise ValueError(f"Equilibrate ions before relaxed stiffness, max |F|={fmax:.6g} eV/angstrom")
            delta,status = _internal_schur(tape,raw[:,:n],dense_atoms=dense_atoms,rtol=rtol,max_iter=max_iter)
        clamped = .5*(raw[:,n:]+raw[:,n:].T)/measure
        elastic = clamped-.5*(delta+delta.T)/measure
        if not np.isfinite(elastic).all():
            raise FloatingPointError("Nonfinite coupled stiffness")
        tensor = np.einsum("ab,aij,bkl->ijkl",elastic,tape.modes,tape.modes)
        return dict(elastic_tensor=tensor,mandel=elastic,fixed_mandel=clamped,force_max=float(fmax),
                    measure=measure,relaxed=relaxed,**status)


def _internal_schur(tape,coupling,*,dense_atoms,rtol,max_iter):
    """Compute Lambda^T K^+ Lambda. Avoid an O(N²) rigid complement in the Krylov route."""
    n,size = tape.n,3*tape.n
    pos = _mlx_numpy_of(tape.batch.positions)
    if n<=dense_atoms:
        U = _internal_ion_map(pos,tape.periodic,np.ones(n))
        K = U.T@tape.columns(0,size)[:,:size]@U
        rhs = U.T@coupling.T
        roots = np.linalg.eigvalsh(.5*(K+K.T))
        if not np.isfinite(roots).all() or roots[0] <= max(1.e-6,1.e-5*roots[-1]):
            raise ValueError("An internal mode is unstable or unresolved in relaxed stiffness")
        return rhs.T@np.linalg.solve(.5*(K+K.T),rhs),dict(solver="dense",iterations=1,residual=0.)
    # A freely suspended wire admits one extra rigid rotation. Project
    # the right hand sides and extend K by the identity on that one mode.
    rotation = None
    if len(tape.periodic)==1:
        v = np.cross(tape.periodic[0]/np.linalg.norm(tape.periodic[0]),pos-pos.mean(0)).ravel()
        if np.linalg.norm(v)>1.e-10:
            rotation = torch.tensor(v/np.linalg.norm(v),dtype=torch.float64)
    def project(x):
        u = _elastic_project(x)
        return u if rotation is None else u-rotation*(u@rotation)
    def apply(x):
        vec = np.zeros((1,tape.size))
        vec[0,:size] = project(x).numpy()
        kx = torch.tensor(_mlx_numpy_of(tape.hvp(tape.ops.const(vec)))[0,:size],dtype=torch.float64)
        y = project(kx)
        return y if rotation is None else y+rotation*(rotation@x)
    stable,steps = _elastic_stability_probe(apply,pos,tape.periodic,max_iter)
    if not stable:
        raise ValueError("Negative or unresolved internal curvature in relaxed stiffness")
    columns,residual = [],0.
    for b in coupling:
        x,status,iterations,error = _elastic_cg(apply,project(torch.tensor(b,dtype=torch.float64)),
                                              max_iter=max_iter,rtol=rtol)
        if status!="converged":
            raise ValueError(f"Internal relaxation failed ({status}, residual {error:.4g})")
        steps += iterations
        residual = max(residual,error)
        columns.append(project(x).numpy())
    return coupling@np.stack(columns).T,dict(solver="hvp_cg",iterations=steps,residual=residual)


def _exact_elastic_output(model,batch,output,options):
    """Inference-only replacement. Training and the strain teacher keep the independent head."""
    training = options["training"]
    if (model.cfg.elastic_eval_mode!="exact_hessian" or (model.training if training is None else training)
            or "elastic_mechanics" not in model.active_sockets or getattr(batch,"_elastic_probe",False)
            or getattr(batch,"_skip_material_readouts",False)):
        return output
    response = options["use_response"] if options["use_response"] is not None else options["use_response_terms"]
    terms = {k:options[k] for k in ("use_domain_terms","use_polarization_terms","use_dispersion_terms",
                                    "use_spin_terms") if options[k] is not None}
    n = _batch_num_graphs(batch)
    tensors,sheets = [],[]
    for i in range(n):
        sub = batch if n==1 else _TGBatch.from_data_list([batch.get_example(i)])
        solver = CoupledForceConstants(model,sub,response=response,terms=terms)
        result = solver.elasticity(ions=model.cfg.elastic_eval_ions)
        tensors.append(result["elastic_tensor"])
        sheets.append(result["mandel"]*_L1_EV_PER_ANGSTROM2_TO_N_PER_M
                      if len(result["mandel"])==3 else np.zeros((3,3)))
    a = batch.positions.new_tensor(np.stack(tensors))
    return dict(output,elastic_tensor=a,elastic_voigt=_elastic_voigt(a),
                stiffness_sheet=batch.positions.new_tensor(np.stack(sheets)))
