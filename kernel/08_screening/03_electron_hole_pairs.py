

@dataclass(frozen=True)
class ScreenedPairOperator:
    """Frozen reciprocal spectral measure of a projected Tamm-Dancoff operator.

    Quadrature poles are signed. They describe an electronic calculation,
    not a measured spectrum, a fundamental gap or a training target.
    Dressed and undressed responses have the same transition-space norm.
    The default projection uses the screened direct interaction. With
    open_multipole the open-boundary exchange acts inside the TDA operator
    and replaces the corresponding term in the live polarization solve.
    crystal_multipole also includes finite reciprocal lattice vectors
    of the projected transition charges. Both include open fields once.
    An absent screening tag denotes the original macroscopic model.
    The dipoles tag selects spatially resolved, variational screening.
    """
    energy: np.ndarray
    linear: np.ndarray
    susceptibility: np.ndarray
    source_frame: str
    steps: int
    rtol: float
    exchange: str = "direct"
    screening: str = "macroscopic"

    def check(self, frame):
        if self.exchange not in ("direct","open_multipole","crystal_multipole"):
            raise ValueError("Unknown electron-hole exchange projection")
        if self.screening not in ("macroscopic","dipoles"):
            raise ValueError("Unknown electron-hole screening model")
        n=len(self.energy)
        a=self.susceptibility
        if (self.energy.shape!=(n,) or np.any(np.diff(self.energy)<0.)
                or self.linear.shape!=(n,6) or a.shape!=(3,3)
                or not all(np.isfinite(x).all() for x in (a,self.energy,self.linear))
                or (not n and (self.steps!=0 or np.any(frame.linear)))
                or not 0.<=self.rtol<1. or (n and self.steps<1) or frame.gap<=_IPA_DEG_EV
                or not np.allclose(a,a.T,atol=1.e-10) or np.linalg.eigvalsh(a)[0]<-1.e-10
                or not re.fullmatch(r"[0-9a-f]{64}",self.source_frame)):
            raise ValueError("Invalid screened operator or missing electronic reference")
        _passive_residues(self.linear,"Indefinite excitonic residue")
        mass=frame.linear.sum(0)
        if np.linalg.norm(self.linear.sum(0)-mass)>1.e-9*np.linalg.norm(mass):
            raise ValueError("Excitation subspace lost oscillator norm")
        return self

    def digest(self,parent):
        h=hashlib.sha256(b"e3mu-fft-tda-v1")
        if self.exchange!="direct":
            h.update(("exchange:"+self.exchange).encode())
        if self.screening!="macroscopic":
            h.update(("screening:"+self.screening).encode())
        h.update(f"{parent}:{self.source_frame}:{self.steps}:{float(self.rtol).hex()}".encode())
        _hash_optical_arrays(h,(self.energy,self.linear,self.susceptibility))
        return h.hexdigest()

    def write(self,g,parent):
        g.attrs.update(schema="e3mu-fft-tda-v1",screening_source=self.source_frame,
                       sha256=self.digest(parent),steps=self.steps,rtol=self.rtol)
        if self.exchange!="direct":
            g.attrs["exchange"]=self.exchange
        if self.screening!="macroscopic":
            g.attrs["screening"]=self.screening
        for k in ("energy","linear","susceptibility"):
            g.create_dataset(k,data=np.asarray(getattr(self,k),dtype="<f8"))

    @classmethod
    def read(cls,g,parent):
        a=g.attrs
        v=cls(*(np.asarray(g[k],np.float64) for k in ("energy","linear","susceptibility")),
              str(a["screening_source"]),int(a["steps"]),float(a["rtol"]),str(a.get("exchange","direct")),
              str(a.get("screening","macroscopic")))
        if a.get("schema")!="e3mu-fft-tda-v1" or v.digest(parent)!=a.get("sha256"):
            raise ValueError("Incompatible or corrupted screened-operator cache")
        if "pair_index" in g and g.file.mode=="r" and g.file.driver in ("sec2","stdio"):
            # Private derived state is never inherited by dataclasses.replace.
            stat=_ipa_index_file(os.path.abspath(g.file.filename))
            object.__setattr__(v,"_index",_PairCauchyIndex.open(g,stat,screened=True))
        return v

    def response(self,grid,width,edge,observation,xp,adjoint,signed,*,_strip=None,_bounds=None):
        if not len(self.energy):
            # No pole at all, including in the resonant archive view.
            z=grid[:,None,None,None]*0.+(edge+signed+width)*0.
            y=z+_barray(np.zeros((3,3,2)),grid,xp)
            return _bcat([y]*(3 if observation>0. else 2),0,xp)
        # Use one rigid shift of the physical operator. Binding is already
        # included in edge. Do not subtract the bare attraction twice.
        op=_ArrayOps(xp,grid)
        expand=op.index(_IPA_EXPAND)
        index=getattr(self,"_index",None)
        if index is not None:
            value=index.evaluate(grid,width,edge,observation,xp,cache=_strip,adjoint=adjoint,
                                 _bounds=_bounds,native_shift=signed)
            if value is not None:
                return value[:,expand].reshape(-1,3,3,2)
        t=op.const(self.energy-self.energy[0])
        linear=self.linear if self.linear.flags.writeable else self.linear.copy()
        def integrate(f,w,offset):
            y=_ipa_fixed_integral(t,linear[None],f,w,xp,None,shift=offset,
                                  positive=True,adjoint=adjoint)
            return y[:,expand].reshape(-1,3,3,2)
        value=integrate(op.concat((grid,-grid),0),width,edge)
        if observation>0.:
            value=op.concat((value,integrate(grid,float(observation),signed)),0)
        return value


@functools.lru_cache(maxsize=2048)
def _orbital_screening_source(path,owner,stat):
    if _ipa_index_file(path)!=stat:
        raise ValueError("Screening archive changed after validation")
    with h5py.File(path,"r") as h:
        g=h[owner]
        a=((2./g["energy"][:])@g["linear"][:])[list(_IPA_EXPAND)].reshape(3,3)
        return str(g.attrs["sha256"]),a


def _pair_bare_alpha(table):
    """Static clamped independent-electron polarizability in extensive A^3."""
    if table.gap<=_IPA_DEG_EV or getattr(table,"thermal",False):
        raise ValueError("An insulating static screening tensor cannot include a Drude carrier")
    return ((2./table.energy)@table.linear)[list(_IPA_EXPAND)].reshape(3,3)


def _orbital_screening_check(electrons,frame):
    if frame.gap<=_IPA_DEG_EV:
        return
    s=frame.screened
    if s is None:
        raise ValueError("An insulating orbital ladder needs a gapped independent screening source")
    # Two Hamiltonians at one geometry need not both be insulating. Never
    # invert a gapless scalar transition to screen a gapped spinor ladder.
    # A self-referenced dielectric is the *bare*, full retained pair measure,
    # with its own occupation and spin multiplicity, never the dressed one.
    key=None
    if electrons.gap>_IPA_DEG_EV and not getattr(electrons,"thermal",False):
        if isinstance(electrons,_IndexedOpticalFrame):
            key,a=_orbital_screening_source(electrons.filename,electrons.owner,electrons.stat)
        else:
            key=electrons.digest()
            a=_pair_bare_alpha(electrons)
    if key!=s.source_frame:
        key=frame.digest()
        a=_pair_bare_alpha(frame)
    if key!=s.source_frame or not np.allclose(a,s.susceptibility,rtol=1.e-10,atol=1.e-10):
        raise ValueError("Screened pair operator does not match the frozen electronic frame")


def _orbital_passive_edge(vertical,qp,binding,op,xp):
    return xp.where(vertical>binding,vertical-binding,op.floor(qp-binding,_IPA_DEG_EV))


def _orbital_edges(frames,active,vertical,qp,binding,op,xp):
    """Origin of the *represented* spectral subspace, not the dark gap.

    Krylov starts at the dipole. Symmetry may disconnect every lowest
    transition. The bottom of that cyclic space can then lie above the
    direct gap, even in the presence of a nonzero direct attraction.
    A scissors operator is scalar in the excitation space. Preserve this
    positive excess on both legs, including the native TDA readout.
    """
    def excess(s):
        e=s.screened.energy
        return max(0.,float(e[0]-s.edges[2])) if len(e) else 0.
    excess_ev=[excess(frames[i]) for i in active]
    if any(excess_ev):
        offset=op.const(excess_ev)
        vertical,qp=vertical+offset,qp+offset
    return _orbital_passive_edge(vertical,qp,binding,op,xp),vertical-binding


def _orbital_dressed_response(frames,active,op,grid,width,vertical,qp,binding,obs,exchange,xp,adjoint,
                               *,job=None,pair_edges=None,bounds=None):
    # A native semilocal calculation can cross the excitonic instability.
    # In that case keep its signed TDA readout (if explicitly requested)
    # distinct from the physical positive-frequency susceptibility.
    if pair_edges is None:
        pair_edges=_orbital_edges(frames,active,vertical,qp,binding,op,xp)
    edge,signed=pair_edges
    values=[]
    for j,i in enumerate(active):
        margin=float(obs[j]) or float(np.max(obs))
        values.append(frames[i].screened.response(grid,width,edge[j],margin,xp,adjoint,
                        signed[j],_strip=None if job is None else _ipa_strip_state(job,("screened",i),xp),
                        _bounds=None if bounds is None else bounds[j]))
    p=op.stack(values)
    if exchange is not None:
        live=[frames[i].screened.exchange=="direct" for i in active]
        if not any(live):
            return p
        if not all(live):
            exchange=exchange*op.const(live)[:,None,None]
        # Same retarded Woodbury solve as for the separable kernel, now
        # with NO additional attraction. The input vertices already carry W.
        eye=_bpair(op.eye(3),xp)
        R=_ipa_complex_inverse3(eye+_ipa_mm(p,_bpair(exchange,xp)[:,None],xp),xp)
        p=_ipa_mm(R,p,xp)
        p=.5*(p+xp.swapaxes(p,-3,-2))
    return p


@dataclass(frozen=True)
class ElectronHoleTransitions:
    """Optical transition subspace of a second electronic calculation.

    Store extensive Cartesian dipole dyads, *not* an interacting spectrum.
    The spinor and scalar Hamiltonians may differ in their filling, k mesh
    and orbital basis. The real symmetric spectral measure represents the
    reciprocal (time-reversal even) susceptibility only. A different source
    for BSE never changes IPA, the carrier density, or the PES.
    """
    energy: np.ndarray
    linear: np.ndarray
    gap: float
    edges: np.ndarray
    pose: np.ndarray
    occupied: int
    spinor: bool
    mesh: int
    fingerprint: str
    source: str = "independent_electronic"
    index: Optional[_PairCauchyIndex] = None
    screened: Optional[ScreenedPairOperator] = None

    def __reduce_ex__(self, protocol):
        # In a DataLoader queue pass just the verified layout. An ordinary
        # pickle (or an edited dataclasses.replace copy) keeps its arrays.
        frame = getattr(self,"_worker_frame",None)
        if frame is not None:
            return _PairFrameMap.resolve,(frame,)
        return super().__reduce_ex__(protocol)

    @classmethod
    def from_orbitals(cls, energy_ev, occupied, kpoints, coefficients, sites, dipole_cv, *,
                      spinor, pose, susceptibility, fingerprint, source_frame,
                      total_occupied=None, rotations=None, steps=420, rtol=0.,
                      source="independent_electronic", probe=None, probe_rtol=1.e-4, info=None,
                      exchange="direct", cell_velocity=None, cell_order=(8,4), exchange_position=None,
                      screening="dipoles", site_response=None, site_widths=None):
        """Compile a frozen direct ladder on a complete Cartesian k mesh.

        Orbitals are rows C[k,n,a] of ket coefficients in an orthogonal
        local lattice gauge. Wrapping atom a by R requires multiplying
        its columns by exp(+i k.R). dipole_cv[k,v,c] is <c|r|v> in A.
        All members of a degenerate manifold must be present. Provide the
        independent clamped electronic susceptibility in extensive A^3.
        The caller specifies the edge-active bands and the total filling
        before trimming core states. No optical labels are consumed.
        With susceptibility=None AND source_frame=None, screen by the
        clamped independent-electron response of this same retained
        subspace. Omitted core/remote bands are then absent from screening.
        Use a separately verified insulating frame when one is available.
        With screening="dipoles", resolve the finite response in the
        open coordinates, using projected electron and hole transition
        densities to distribute the clamped input. Optional site_response
        (N,3,3) in angstrom^3 and site_widths (N,) in angstrom override
        the partition and estimated Gaussian widths. Include these inputs
        in the electronic fingerprint if supplied. The original spatially
        averaged dielectric is available with screening="macroscopic".
        Optional exchange="open_multipole" embeds the finite-profile
        open-boundary exchange into the same frozen TDA projection.
        This resolves no periodic G_parallel != 0 exchange images.
        With exchange="crystal_multipole" add the bare Coulomb fields
        of the same Gaussian charge basis at finite reciprocal lattice
        vectors. With exchange_position=None the finite bulk fields use
        site monopoles only. Optional exchange_position is one Hermitian
        (3,n_site_orbitals,n_site_orbitals) array in angstrom per atom,
        in the same orthogonal ket order. Use intra-atomic dipoles relative
        to that atom. Do not include a wrapped diagonal site coordinate.
        The exact open dipole supersedes the sum already represented by
        those moments. Include the operators in the electronic fingerprint.

        To resolve under-sampled avoided crossings pass the Hermitian
        derivatives dH/dk in the same retained eigenframe, in eV Angstrom,
        as cell_velocity[k,i,j,xyz]. Only unresolved Voronoi cells are
        integrated with positive subcells. The two orders set radial and
        face quadrature. The screened direct potential still has the
        resolution of the original uniform mesh. This is a frozen
        quadrature, not a derivative through an adaptive grid.

        By default use a fixed Krylov depth. With probe=omega+1j*eta
        (eV), steps is a hard upper budget. Stop when the estimated relative
        Frobenius error over these points is <= probe_rtol or raise on
        exhaustion. The optional info dictionary records the estimate.
        This controls projection of the chosen bare ladder only. It does
        not certify orbital truncation, a different linewidth, pole
        positions, dark states or the subsequent exchange dressing.
        """
        pose=np.asarray(pose,float)
        k=np.asarray(kpoints,float)
        e=np.asarray(energy_ev,float)
        v=np.asarray(dipole_cv,np.complex128)
        C=np.asarray(coefficients,np.complex128)
        n=int(occupied)
        total=n if total_occupied is None else int(total_occupied)
        if (pose.ndim!=2 or pose.shape[1]!=4 or len(pose)<4 or not np.isfinite(pose).all()
                or not np.isin(pose[-3:,0],[0,1]).all() or k.ndim!=2 or k.shape[1]!=3
                or e.ndim!=2 or len(e)!=len(k) or not np.isfinite(e).all()
                or np.any(np.diff(e,axis=1)<-1.e-9) or C.shape[:2]!=e.shape or C.ndim!=3
                or not 0<n<e.shape[1] or total<n or occupied!=n
                or not np.isfinite(v).all() or v.shape!=(len(k),n,e.shape[1]-n,3)):
            raise ValueError("Invalid orbital frame, energy order or Cartesian source")
        if (susceptibility is None)!=(source_frame is None) or not len(e):
            raise ValueError("Supply the dielectric and its electronic digest together")
        gap=float(e[:,n].min()-e[:,n-1].max())
        eps=(e[:,None,n:]-e[:,:n,None])
        if gap<=_IPA_DEG_EV:
            raise ValueError("A bound-pair operator requires an insulating filling")
        f=cls.from_dipoles(eps,v,(1. if spinor else 2.)/len(k),gap=gap,direct=eps.min(),
                           pose=pose,occupied=total,spinor=spinor,mesh=1,
                           fingerprint=fingerprint,source=source,rotations=rotations)
        cells=None
        if cell_velocity is not None:
            cells=_PairCellGalerkin.build(e,k,n,v,pose,cell_velocity,cell_order,info)
        if cells is not None:
            eps=cells.energy
            v=cells.dipole*np.sqrt(cells.weights)[:,None,None,None]
            f=cls.from_dipoles(eps,v,(1. if spinor else 2.)/len(k),gap=cells.gap,
                               direct=cells.direct,pose=pose,occupied=total,spinor=spinor,
                               mesh=1,fingerprint=fingerprint,source=source,rotations=rotations)
        A=_pair_bare_alpha(f) if susceptibility is None else np.asarray(susceptibility,float)
        if exchange_position is not None:
            count=len(pose)-3
            if exchange!="crystal_multipole" or len(exchange_position)!=count:
                raise ValueError("Local transition dipoles require one crystal_multipole operator per atom")
            exchange_position=tuple(np.asarray(X,np.complex128) for X in exchange_position)
            for i,X in enumerate(exchange_position):
                b=int(np.count_nonzero(np.asarray(sites)==i))
                if X.shape!=(3,b,b) or not np.isfinite(X).all() or not np.allclose(
                        X,X.conj().transpose(0,2,1),rtol=1.e-10,atol=1.e-10):
                    raise ValueError("Supply Hermitian site-relative dipoles in the orthogonal orbital basis")
        if screening=="dipoles" and site_response is None:
            if A.shape!=(3,3) or not np.isfinite(A).all():
                raise ValueError("Expected a finite static 3x3 response")
            site_response=_orbital_site_response(C,sites,n,eps,v,cells,A,len(pose)-3)
        W,ids=_orbital_transfer(k,pose,A,screening=screening,site_response=site_response,
                                site_widths=site_widths)
        shape=np.ones(3,int)
        shape[pose[-3:,0].astype(bool)]=W.shape[:-2]
        _ipa_velocity_stars(pose,tuple(shape),k,rotations,None)
        f=replace(f,mesh=int(max(shape)))
        if source_frame is None:
            source_frame=f.digest()
        direct=_orbital_direct(W,C[ids],sites,n,rtol,cells=cells,addresses=ids)
        if cells is None:
            eps,C,v=eps[ids],C[ids],v[ids]
        if exchange in ("open_multipole","crystal_multipole"):
            direct=_open_exchange_action(direct,C,sites,n,v,pose,A,
                               (1. if spinor else 2.)*COULOMB_EV_ANGSTROM/len(k),cells=cells,
                               crystal=exchange=="crystal_multipole",position=exchange_position,
                               widths=None if screening!="dipoles" else
                               _orbital_local_clouds(pose,A,site_response,site_widths)[0])
        elif exchange!="direct":
            raise ValueError("Select direct, open_multipole or crystal_multipole for pair exchange")
        X=v.reshape(-1,3)*math.sqrt((1. if spinor else 2.)*COULOMB_EV_ANGSTROM/len(k))
        (t,u),_,count=_orbital_krylov(eps.ravel(),X,direct,steps,probe=probe,
                                      probe_rtol=probe_rtol,info=info,embedded=False)
        R=_real_dipole_dyad(u)
        if rotations is not None:
            R=sum(g@R@g.T for g in np.asarray(rotations))/len(rotations)
        operator=ScreenedPairOperator(t,R.reshape(-1,9)[:,_IPA_DYADS],
                                      A,source_frame,count,float(rtol),exchange,screening)
        return replace(f,screened=operator.check(f))

    @classmethod
    def from_dipoles(cls, transition_ev, dipole_angstrom, weights, *, gap, direct, pose, occupied, spinor, mesh,
                     fingerprint, source="independent_electronic", rotations=None):
        """Weights include spin multiplicity, the integration weight and the
        occupation difference. Trace over complete degenerate spaces before
        trimming. Symmetry averaging requires full verified k stars.
        """
        t = np.asarray(transition_ev, np.float64)
        x = np.asarray(dipole_angstrom, np.complex128)
        w = np.broadcast_to(np.asarray(weights, np.float64), t.shape)
        if x.shape != (*t.shape,3) or not np.isfinite(w).all() or np.any(w < 0.):
            raise ValueError("Expected a physical vector and nonnegative weight for each transition")
        r = _real_dipole_dyad(x)
        r = r.reshape(-1,3,3)*(COULOMB_EV_ANGSTROM*w.reshape(-1,1,1))
        if rotations is not None:
            ops = np.asarray(rotations, np.float64)
            if (ops.ndim!=3 or ops.shape[1:]!=(3,3) or not len(ops)
                    or not np.allclose(ops@ops.transpose(0,2,1),np.eye(3),atol=1.e-8,rtol=0.)):
                raise ValueError("Invalid reciprocal star transforms")
            r = sum(u@r@u.T for u in ops)/len(ops)
        return cls(t.ravel(),r.reshape(-1,9)[:,_IPA_DYADS],float(gap),
                   np.array([gap,direct,direct],np.float64),np.asarray(pose,np.float64),
                   int(occupied),bool(spinor),int(mesh),fingerprint,source).verify()

    def verify(self):
        n = len(self.energy)
        if (self.source not in ("independent_electronic","projected_train","trained_band")
                or re.fullmatch(r"[0-9a-f]{64}",self.fingerprint) is None or self.mesh<1 or self.occupied<1
                or not math.isfinite(self.gap) or self.edges.shape!=(3,) or self.edges[0]!=self.gap
                or self.edges[2]<max(0.,self.gap)-1.e-9 or self.edges[2]>self.edges[1]+1.e-9
                or self.pose.ndim!=2 or self.pose.shape[1]!=4 or len(self.pose)<4
                or self.energy.shape!=(n,) or self.linear.shape!=(n,6)
                or not all(np.isfinite(q).all() for q in (self.edges,self.energy,self.linear,self.pose))
                or (n and (self.energy.min()<_IPA_DEG_EV or self.energy.min()+1.e-9<self.edges[2]))
                or (not n and self.gap>_IPA_DEG_EV)):
            raise ValueError("Invalid electron-hole transition frame")
        _passive_residues(self.linear,"Non-passive electron-hole oscillator")
        if self.screened is not None:
            self.screened.check(self)
        return self

    def digest(self):
        h=hashlib.sha256(b"e3mu-pair-space-v1")
        h.update(f"{self.mesh}:{self.occupied}:{int(self.spinor)}:{self.source}:{self.fingerprint}".encode())
        _hash_optical_arrays(h,(self.energy,self.linear,self.edges,self.pose))
        return h.hexdigest()

    def write(self, node, *, linewidth_strips=(), limit_ev=12., span_ev=.1):
        self.verify()
        node.attrs.update(schema="e3mu-pair-space-v1", units="eV,angstrom,extensive",
                          occupied=self.occupied,spinor=int(self.spinor),source=self.source,
                          mesh=self.mesh,fingerprint=self.fingerprint,sha256=self.digest())
        for key in ("energy","linear","edges","pose"):
            node.create_dataset(key,data=np.asarray(getattr(self,key),dtype="<f8"))

        if len(linewidth_strips):
            _eh_write_jets(node,self,linewidth_strips,float(limit_ev),float(span_ev))
        if self.screened is not None:
            self.screened.write(node.create_group("screened"),self.digest())
            if len(linewidth_strips) and len(self.screened.energy)>=512:
                _screened_write_jets(node["screened"],self.screened,
                                      tuple(node["pair_index"].attrs["lower_ev"]),float(limit_ev))

    @classmethod
    def read(cls,node):
        if node.file.mode=="r" and node.file.driver in ("sec2","stdio"):
            return _ipa_archive_frame(node,os.path.abspath(node.file.filename),pair=cls)
        return cls._decode(node)

    def oscillator_metric(self,span):
        """Static Y^T Y in eV angstrom^3, extensive and mesh-normalized."""
        f = span/(span+np.maximum(self.energy-self.edges[2],0.))
        return ((f*f)@self.linear)[list(_IPA_EXPAND)].reshape(3,3)

    @classmethod
    def _decode(cls,node):
        a=node.attrs
        if (a.get("schema")!="e3mu-pair-space-v1" or a.get("units")!="eV,angstrom,extensive"
                or int(a["spinor"]) not in (0,1)):
            raise ValueError("Unrecognized electron-hole schema, spin or units")
        arrays=[np.asarray(node[k],np.float64) for k in ("energy","linear","edges","pose")]
        t,r,edges,pose=arrays
        item=cls(t,r,float(edges[0]),edges,pose,int(a["occupied"]),bool(a["spinor"]),
                 int(a["mesh"]),str(a["fingerprint"]),str(a["source"]))
        if item.digest()!=a.get("sha256"):
            raise ValueError("Electron-hole checksum mismatch")
        if "screened" in node:
            item=replace(item,screened=ScreenedPairOperator.read(node["screened"],item.digest()))
        return item.verify()


    def moments(self, grid, width, shift, binding, xp=torch, *, span=.1,
                observation=0., adjoint=True, anchor=True, _strip=None,_bounds=None,_bare=False, observation_delta=None):
        """Fold an arbitrary number of insulating pairs into 6x6 polarizabilities.

        X contains independent Cartesian dipoles including positive occupation,
        spin and k weights, with the elementary Coulomb constant absorbed.
        Realify its rows for a time-reversal even system. Y = F X is the
        localized bright subspace with F = a/(a+T-direct). The energy scale
        a is the support of the interaction, not an artificial lifetime.
        All three moments have units of angstrom cubed. Their construction
        never references a measured spectrum, binding, or band gap.
        A bare readout uses X alone. Neither the mixed X,Y nor the Y,Y
        susceptibility enters the independent-electron reference.
        """
        if _bare and anchor:
            raise ValueError("An interaction anchor requires the full bright-pair moments")
        if not math.isfinite(span) or span<=0. or self.gap<=_IPA_DEG_EV or not len(self.energy):
            raise ValueError("Bright-pair moments require an insulator and a positive energy support")
        if _epc_guard_digits(width,xp):
            with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
                def wide(x):
                    return x.double() if xp is torch else x.astype(mx.float64)
                return self.moments(wide(grid),wide(width),wide(shift),wide(binding),xp,span=span,
                    observation_delta=None if observation_delta is None else wide(observation_delta),
                    observation=observation,adjoint=adjoint,anchor=anchor,_strip=_strip,_bounds=_bounds,
                    _bare=_bare)
        op = _ArrayOps(xp,grid)
        # Contract at z and -z* on the unmodified transition grid. Do not
        # apply the attraction to negative poles a second time.
        energy = self.energy
        observed = shift if observation_delta is None else shift-observation_delta
        cached = self.index.evaluate(grid,width,shift,observation,xp,cache=_strip,adjoint=adjoint,
                                     native_shift=None if observation_delta is None else observed,
                                     _bounds=_bounds,_bare=_bare) if (
            len(energy)>=1024 and self.index is not None and (_bare or self.index.span==span)) else None
        if cached is None or anchor:
            t = op.const(energy if energy.flags.writeable else energy.copy())
            coeff = self.linear if _bare else _eh_coefficients(energy,self.linear,self.edges[2],span)
        expand = op.index(_IPA_EXPAND)
        count = 1 if _bare else 3
        def expand6(a):
            return a.reshape(-1,count,6,2)[:,:,expand].reshape(-1,count,3,3,2)
        def integrate(w,eta,offset=shift):
            return expand6(_ipa_fixed_integral(t,coeff[None],w,eta,xp,None,
                           shift=offset,positive=True,adjoint=adjoint))
        if cached is not None:
            result = expand6(cached)
        else:
            pieces = [integrate(op.concat((grid,-grid),0),width)]
            if observation>0.:
                pieces.append(integrate(grid,float(observation),observed))
            result = op.concat(pieces,0) if len(pieces)>1 else pieces[0]
        if not anchor:
            return result,None
        # A negative native excitation cannot define a stable response.
        # Bound the interaction on the *positive* side of the stability
        # boundary, but keep the signed margin as a separate diagnostic.
        direct = float(self.edges[2])+shift
        margin = direct-binding
        lower = xp.minimum(direct*.5,op.const(1.e-3))
        probe = xp.minimum(direct-lower,xp.maximum(lower,margin))
        # O(N) real contractions with the live binding and scissor.
        a = (1./(t+shift-probe)) @ op.const(coeff)
        ref = a.reshape(3,6)[:,expand].reshape(3,3,3)
        return result,ref


def _eh_radial_screening(d, alpha, width, reduced_mass=.5):
    """One-scale variational prior in the open-boundary Coulomb kernel.

    Lengths in angstrom. alpha is the independent static *reduced*
    polarizability along the periodic subspace (A^(3-d)), before adding
    any vacuum identity or a fitted local field. Integrating 4pi/Q^2 over
    Gaussian transverse densities gives v_d. W=v_d/(1+alpha*q^2*v_d)
    contains no volume or vacuum from the open axes. A normalized Gaussian
    relative state has density transform F=exp(-q^2*a^2/4) and kinetic
    energy d*hbar^2/(4*mu*a^2). The default mu is two bare masses in the
    relative coordinate. It is a scale prior, not an effective mass fit.

    The second output is the positive coherent fraction int W F^2/int W F.
    We use this ratio to partition an approximate interaction, not to add
    a second binding energy. The Gaussian variational bound is only for
    the stated continuum model. Molecular pairs use a finite charging
    estimate instead of a fictitious periodic effective mass.
    """
    if d not in (0,1,2,3) or not (alpha>=0. and width>0. and reduced_mass>0.
                    and np.isfinite([alpha,width,reduced_mass]).all()):
        raise ValueError("Invalid screened-pair geometry, susceptibility or mass")
    if not d:
        # Two identical normalized charge Gaussians. Isotropic dipole
        # reaction D=(1/3) int 4pi exp(-w^2 q^2) d^3q/(2pi)^3.
        den = math.sqrt(math.pi)*width
        return COULOMB_EV_ANGSTROM/(den+alpha/(6.*width**2)),0.
    # On the logarithmic coordinate the radial measure is q^d d log q.
    # The omitted near-zero interval is regular and vanishes with q_min.
    step=.0625
    q=np.exp(np.arange(-30.,6.+step,step))
    if d==3:
        v=4.*math.pi/q**2
    elif d==2:
        from scipy.special import erfcx
        v=(2.*math.pi/q)*erfcx(width*q)
    else:
        from scipy.special import exp1
        x=(width*q)**2
        # e^x E1(x) at large x. Avoid overflow in the scaled function.
        v=np.empty_like(x)
        lo=x<=128.
        v[lo]=np.exp(x[lo])*exp1(x[lo])
        inv=1./x[~lo]
        z=np.ones_like(inv)
        for j in range(10,0,-1):
            z=1.-j*inv*z
        v[~lo]=inv*z
    weight=(COULOMB_EV_ANGSTROM*step/(math.pi,2.*math.pi,2.*math.pi**2)[d-1]*
            q**d*v/(1.+q*q*(alpha*v)))
    kinetic=d*_EPC_HBAR2_ME/(4.*reduced_mass)
    def energy(radius):
        return np.exp(-.25*(radius[...,None]*q)**2)@weight-kinetic/radius**2
    radius=np.exp(np.arange(-3.,18.1,.25))
    j=int(np.argmax(energy(radius)))
    lo,hi=radius[max(0,j-1)],radius[min(len(radius)-1,j+1)]
    for _ in range(6):
        trial=np.linspace(lo,hi,13)
        j=int(np.argmax(energy(trial)))
        lo,hi=trial[max(0,j-1)],trial[min(len(trial)-1,j+1)]
    a=.5*(lo+hi)
    f=np.exp(-.25*(q*a)**2)
    attraction=float(f@weight)
    binding=attraction-kinetic/a**2
    if binding<=0. or not math.isfinite(binding):
        raise ValueError("The screened-pair variational state is unresolved")
    return binding,float((f*f)@weight)/attraction


def _eh_variational_scale(pose,alpha):
    flags=pose[-3:,0].astype(bool)
    cell=pose[-3:,1:][flags]
    d=int(flags.sum())
    x=pose[:-3,1:]
    A=.5*(alpha+alpha.T)
    P=cell.T@np.linalg.solve(cell@cell.T,cell) if d else np.zeros((3,3))
    spread=(x-x.mean(axis=0))@(np.eye(3)-P)
    variance=np.sum(spread**2)/(len(x)*max(1,3-d))
    radius=(max(0.,float(np.trace(A)))/(3.*len(x)))**(1./3.)
    width=math.sqrt(variance+.2*radius**2)
    if not width>0.:
        return 0.,0.
    scalar=(np.sum(A*P)/(d*math.sqrt(np.linalg.det(cell@cell.T))) if d else np.trace(A)/3.)
    return _eh_radial_screening(d,max(0.,float(scalar)),width)
