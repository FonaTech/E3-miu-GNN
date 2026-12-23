

class _LocalizedOpticalGrid:
    """One localized TR-invariant cell Hamiltonian in eV and angstrom.

    Integer translations, phase exp(+2 pi i k.R), k fractional. H_R can
    represent H-E0 S with energy_zero_ev=E0. Position is <p0|r-R/2|qR>,
    never the bare dipole or a velocity in an unrelated eigenframe.
    Spinors use adjacent up/down pairs of real local functions.
    """
    schema="e3mu-localized-grid-v1"

    def __init__(self,node,pose,mesh,spinor):
        a=node.attrs
        origin=str(a["source_sha256"])
        self.zero=float(a.get("energy_zero_ev",0.))
        if (not np.isfinite(self.zero) or not re.fullmatch("[0-9a-f]{64}",origin) or
                a.get("basis")!="cell midpoint" or a.get("units")!="eV,angstrom" or
                spinor and a.get("spin_order")!="interleaved"):
            raise ValueError("Check localized basis, units, spin convention, energy origin and source SHA256")
        if any(k in node for k in ("response_vertices","k_fractional","hbar_velocity","weights")):
            raise ValueError("Keep localized operators separate from eigenstate grids and field vertices")
        self.mesh=mesh
        axes=pose[-3:,0].astype(bool)
        cell=pose[-3:,1:]
        if axes.any() and np.linalg.matrix_rank(cell[axes])!=int(axes.sum()):
            raise ValueError("Singular periodic lattice")
        n=node["H_R"].shape[-1]
        if n<2 or spinor and n%2:raise ValueError("Check localized basis size and spin")
        self.n=n
        tag=hashlib.sha256(repr((self.schema,origin,self.zero,mesh,spinor,int(a["occupied"]))).encode())
        def read(key):
            v=np.ascontiguousarray(node[key][:])
            tag.update(repr((key,v.shape,v.dtype.str)).encode())
            tag.update(v)
            return v
        def shells(key,names):
            r=read(key)
            if (r.ndim!=2 or r.shape[1]!=3 or not len(r) or r.dtype.kind!="i" or
                    np.any(r[:,~axes]) or np.any((r<-2**31)|(r>=2**31))):
                raise ValueError("Use integer translation triples only along periodic lattice vectors")
            r=r.astype(np.int64,copy=False)
            index={tuple(v):j for j,v in enumerate(r)}
            rev=np.asarray([index.get(tuple(-v),-1) for v in r])
            if len(index)!=len(r) or rev.min()<0:
                raise ValueError("List each translation once and supply its reciprocal partner")
            blocks=[]
            for name in names:
                m=read(name)
                if m.dtype.kind not in "fc" or m.shape!=(len(r),*((3,) if name=="position_R" else ()),n,n):
                    raise ValueError("Check localized orbital dimensions for "+name)
                scale=max(1.,float(np.max(abs(m))))
                tol=(2.e-6 if m.real.dtype.itemsize<=4 else 1.e-10)*scale
                if not np.isfinite(m).all() or np.max(abs(m[rev]-m.conj().swapaxes(-1,-2)))>tol:
                    raise ValueError("Inconsistent real-space reciprocity for "+name)
                if spinor:
                    t=m.reshape(*m.shape[:-2],n//2,2,n//2,2)
                    partner=t[...,::-1,:,::-1].conj()*np.array([[1.,-1.],[-1.,1.]])[:,None,:]
                    error=np.max(abs(t-partner))
                else:error=np.max(abs(m.imag))
                if error>tol:raise ValueError("Broken localized time reversal for "+name)
                blocks.append(m.astype(np.complex128 if np.iscomplexobj(m) else np.float64,copy=False))
            return r,r@cell,blocks
        self.h=shells("h_offsets",("H_R",))
        self.s=shells("metric_offsets",("S_R","position_R"))
        if "edge_witness" in node:read("edge_witness")
        self.fingerprint=tag.hexdigest()

    def _planes(self):
        # Time reversal suffices. Do not assume a point group or drop
        # half-weight boundary points. Cap scratch by splitting long slabs.
        shape=np.asarray(self.mesh)
        order=np.argsort(-shape,kind="stable")
        side=shape[order]
        split=1
        while split<3 and math.prod(side[split:])*self.n**2*32*16>128*2**20:split+=1
        for head in np.ndindex(*side[:split]):
            if 2*head[0]>side[0]:break
            tail=tuple(side[split:])
            q=np.zeros((math.prod(tail),3),np.int64)
            q[:,order[:split]]=head
            if tail:q[:,order[split:]]=np.indices(tail).reshape(len(tail),-1).T
            i=np.ravel_multi_index(q[:,order].T,tuple(side))
            j=np.ravel_multi_index((-q[:,order]%side).T,tuple(side))
            keep=i<=j
            if np.any(keep):
                yield order,split,head,tail,keep,1+(i[keep]!=j[keep]).astype(np.int64)

    def _jets(self,shell,plane,first):
        r,L,blocks=shell
        order,split,head,tail,keep,_=plane
        # Contract translations Fourier-wise. The analytic derivatives use
        # Cartesian L before any periodic aliasing on the integration grid.
        v=r[:,order]
        phi=np.exp(2j*np.pi*(v[:,:split]@(head/np.asarray(self.mesh)[order[:split]])))
        rows=math.prod(tail)
        ids=np.ravel_multi_index((v[:,split:]%tail).T,tail) if tail else np.zeros(len(v),int)
        try:
            from scipy.sparse import csr_matrix
        except ImportError:csr_matrix=None
        def evaluate(x,c):
            w=phi*c
            m=x.reshape(len(v),-1)
            if csr_matrix is not None:
                mat=csr_matrix((w,(ids,np.arange(len(w)))),shape=(rows,len(w)))
                out=mat@m
            else:
                out=np.zeros((rows,m.shape[1]),np.complex128)
                np.add.at(out,ids,w[:,None]*m)
            if tail:
                out=np.fft.ifftn(out.reshape(*tail,-1),axes=tuple(range(len(tail))))*rows
            out=out.reshape(rows,*x.shape[1:])[keep]
            return .5*(out+out.conj().swapaxes(-2,-1))
        deriv=[1.]
        if not first:
            deriv.extend(1j*L.T)
            deriv.extend(-L[:,a]*L[:,b] for a in range(3) for b in range(a,3))
        def packet(x,terms):
            y=np.stack([evaluate(x,c) for c in terms],1)
            return torch.view_as_real(torch.from_numpy(y))
        return packet(blocks[0],deriv),None if first or len(blocks)==1 else packet(blocks[1],deriv[:4])

    def frames(self,chunk,first):
        for plane in self._planes():
            h,_=self._jets(self.h,plane,first)
            s,b=self._jets(self.s,plane,first)
            for i in range(0,len(h),chunk):
                ix=slice(i,i+chunk)
                if first:
                    e,_=_band_eigh(h[ix,0],s[ix,0],torch)
                    yield (e+self.zero,)
                else:
                    e,v,w,f=BandOpticalBaselineSolver.covariant_operators(h[ix],s[ix],(b[ix,0],b[ix,1:]))
                    yield e+self.zero,v,w,f

    @classmethod
    def prepare(cls,node,pose,settings,spinor):
        if settings.refinement=="cells":
            raise ValueError("For localized electrons choose Uniform k-point grid (--refinement mesh) or Keep supplied k points")
        if settings.operator_frame!="input" or settings.field_vertices=="required":
            raise ValueError("Supply the final localized operator with As supplied. Field vertices need the eigenstate format")
        a=node.attrs
        original=_ipa_mesh_shape(a["mesh"],pose[-3:,0])
        mesh=original if settings.refinement=="supplied" or settings.target_mesh is None else _ipa_mesh_shape(
             settings.target_mesh,pose[-3:,0])
        grid=cls(node,pose,mesh,spinor)
        edge=_ipa_checked_edges(node["edge_witness"][:] if "edge_witness" in node else None)
        mult=np.concatenate([p[-1] for p in grid._planes()])
        info=dict(input_mesh=original,target_mesh=mesh,levels=grid.n,input_fingerprint=grid.fingerprint,
                  source_sha256=a["source_sha256"],connection_curvature="cell midpoint",
                  representatives=len(mult),local_commutator=False)
        # Pass one only needs H and S at k. The second pass checks
        # bit-identical levels before contracting any velocity vertices.
        first=True
        def frames():
            nonlocal first
            stream=grid.frames(int(settings.chunk),first)
            first=False
            return stream
        table=FrozenOpticalTransitions.compile(frames,int(a["occupied"]),pose,mesh=mesh,
            spinor=spinor,source=str(a.get("source","independent_electronic")),fingerprint=grid.fingerprint,
            eta=settings.eta_ev,multiplicity=mult,edge_witness=edge,
            thermal_kbt_ev=None if settings.occupations=="legacy" else settings.kbt_ev,
            thermal_when_unresolved=settings.occupations=="unresolved",shg_quadrature=settings.shg_quadrature,_ward_info=info)
        info.update(kbt_ev=None if table.thermal is None else table.thermal.kbt,estimated_gap_ev=table.gap)
        _optical_dc_diagnostic(info,())
        return table,info


def _compile_velocity_row(node,pose,settings):
    """One complete nonmagnetic k torus. Read no response targets or training labels."""
    a=node.attrs
    def flag(k):
        value=a.get(k)
        if not isinstance(value,(bool,np.bool_)):raise ValueError("Declare the boolean "+k)
        return bool(value)
    if (node["pose"].shape!=pose.shape or not np.allclose(node["pose"][:],pose,rtol=0.,atol=2.e-6)):
        raise ValueError("Electronic inputs refer to a different geometry or site order")
    n=a["occupied"]
    if isinstance(n,bool) or not isinstance(n,(int,np.integer)):raise ValueError("Expected an integer occupied rank")
    if not flag("time_reversal"):raise ValueError("Optical preparation requires time reversal")
    if a["schema"]==_LocalizedOpticalGrid.schema:
        return _LocalizedOpticalGrid.prepare(node,pose,settings,flag("spinor"))
    if (a.get("schema")!="e3mu-velocity-grid-v1"
            or a.get("units")!="eV,angstrom" or str(a.get("basis",""))!="orthonormal eigenstates"):
        raise ValueError("Expected e3mu-velocity-grid-v1 in orthonormal eigenstates, with energies in eV")
    local,spinor=flag("local_commutator"),flag("spinor")
    mesh=_ipa_mesh_key(a["mesh"])
    target=mesh if settings.target_mesh is None else settings.target_mesh
    if settings.refinement=="supplied":target=None
    elif settings.refinement=="cells":target=("cubature",target,*settings.orders)
    if local==("velocity_derivative" in node):
        raise ValueError("Declare the local commutator or supply D_b(hbar v_a), never both")
    derivative=node.get("velocity_derivative")
    if derivative is not None and derivative.dtype.kind not in "fc":raise ValueError("Expected real or complex covariant derivative")
    # Bind the electronic source identity to the numerical operators too.
    # The source SHA256 may identify a separate first-principles calculation.
    provenance=str(a["source_sha256"])
    if not re.fullmatch("[0-9a-f]{64}",provenance):
        raise ValueError("Declare the source SHA256 in lowercase hexadecimal")
    summary,cached=_velocity_grid_hash(node,settings.chunk,True)
    details={}
    policy=getattr(settings,"field_vertices","auto")
    attach=policy!="ignore" and "response_vertices" in node
    if not attach and policy=="required":
        raise ValueError("Missing response_vertices for this electronic frame")
    if attach:
        issue=_vertex_advice(dict(vars(settings),strips=settings.index_mode))
        if issue:raise ValueError(issue)
    opt={k:node[k][:] for k in ("rotations","weights","edge_witness") if k in node}
    V=cached.get("hbar_velocity",node["hbar_velocity"])
    W=cached.get("velocity_derivative",derivative)
    if "connection_curvature" in node:
        opt["connection_curvature"]=cached.get("connection_curvature",node["connection_curvature"])
        details["connection_curvature"]="explicit"
    else:details["connection_curvature"]="local" if local else "off-block"
    with _optical_operator_grid(node,settings,node["energies"][:],V,W,summary,opt,details) as (levels,V,W):
        grid=FrozenOpticalTransitions.from_velocity_grid(levels,V,int(n),pose,
                mesh=mesh,k_fractional=node["k_fractional"][:],fingerprint=summary.hexdigest(),time_reversal=True,
                spinor=spinor,velocity_derivative=W,local_commutator=local,eta=settings.eta_ev,
                thermal_kbt_ev=None if settings.occupations=="legacy" else settings.kbt_ev,
                thermal_when_unresolved=settings.occupations=="unresolved",
                refinement_mesh=target,refinement_info=details,shg_quadrature=settings.shg_quadrature,
                source=str(a.get("source","independent_electronic")),chunk=settings.chunk,**opt)
    if attach:
        grid=CollectiveOpticalResidues._from_velocity(node,grid)
        details.update(microscopic_response=grid.collective.schema,
                       response_sha256=node["response_vertices"].attrs["sha256"])
    details.update(source_sha256=provenance,kbt_ev=None if grid.thermal is None else grid.thermal.kbt,
                   input_mesh=mesh,estimated_gap_ev=grid.gap,local_commutator=local,
                   input_fingerprint=grid.fingerprint,levels=node["energies"].shape[-1])
    return grid,details


def _prepare_optical_inputs(values):
    """Create an immutable view or standalone copy. Publish only complete, re-opened tables."""
    settings,_=_prepare_optics_options(values)
    bundle,operators,out=(Path(p) for p in (settings.bundle,settings.operators,settings.out))
    before=tuple(_source_identity(p) for p in (bundle,operators))
    out.parent.mkdir(parents=True,exist_ok=True)
    linked=settings.storage=="link"
    with tempfile.TemporaryDirectory(dir=out.parent)as scratch:
        path=Path(scratch)/"building.h5"
        with h5py.File(bundle,"r")as f,h5py.File(operators,"r")as op,h5py.File(path,"x")as dest:
            S=f["structures"]
            ptr=S["atom_ptr"][:]
            count=len(ptr)-1
            if (count<1 or ptr[0]!=0 or not np.all(ptr[1:]>ptr[:-1]) or ptr[-1]!=len(S["atomic_numbers"])
                    or S["positions"].shape!=(ptr[-1],3) or S["pbc"].shape!=(count,3) or S["cell"].shape!=(count,3,3)):
                raise ValueError("Invalid canonical structure archive")
            driven = CollectiveOpticalResidues.required_edge({
                k: np.asarray(f["grids/"+k+"_energy"]).reshape(-1) for k in ("rpa","shg")
                if "grids/"+k+"_energy" in f}) if settings.field_vertices=="required" else None
            items=op["velocity_grids"]
            rows=set(items)
            keys=set(map(str,range(count)))
            old=f.get("ipa_transitions",{})
            if not rows or not rows<=keys or not (rows==keys or
                    settings.coverage=="update" and keys-rows<=set(old)):
                raise ValueError("Supply every structure or select update with valid existing rows")
            if settings.orbital_defect_ratio and rows!=keys:
                raise ValueError("Rebuild all rows for an orbital defect check")
            if "electron_hole" in f:
                raise ValueError("Prepare bare electrons first. Rebuild the paired screening source against this archive.")
            def preserve(name):
                if linked:
                    dest[name]=h5py.ExternalLink(os.path.relpath(bundle,out.parent),"/"+name)
                else:
                    f.copy(f[name],dest,name=name,expand_external=True,expand_soft=True)
            for name in f:
                if name in ("ipa_transitions","velocity_grids","optical_preparation","optical_symmetry"):continue
                if name=="electronic" and linked:
                    dest.create_group(name).attrs.update(f[name].attrs)
                    for k in f[name]:preserve(name+"/"+k)
                else:preserve(name)
            dest.attrs.update(f.attrs)
            meta=dest.create_group("optical_preparation")
            meta.attrs.update(schema="e3mu-optics-preparation-v1",settings=json.dumps({
                k:v for k,v in vars(settings).items() if k not in ("out","bundle","operators")}))
            dest.create_group("ipa_transitions")
            ranks,spinors=[],[]
            def occupation(i,q):
                ranks.append(int(q.occupied))
                spinors.append(bool(q.spinor))
                if "electronic" not in f:return
                group=f["electronic"]
                record=_QuantumRecord()
                for k in ("n_occupied","active_electrons"):
                    if k in group:
                        source=_quantum_field(group,k,count)
                        selection,mask=_quantum_selection(source,i,count)
                        if not np.all(np.isfinite(mask)) or not np.all(np.asarray(mask)>0):
                            raise ValueError(f"Unspecified {k} at row {i}")
                        record.inputs[k]=_band_occupation_count(source[0][selection])
                _quantum_frame(record,group,i)
                r=record.inputs
                if (r.get("n_occupied",q.occupied)!=q.occupied or r.get("enable_soc",q.spinor)!=q.spinor):
                    raise ValueError(f"Inconsistent occupied rank or spinor convention in row {i}")
            sizes=dict(thermal=0,insulating=0,legacy_carriers=0,kept=count-len(rows))
            for i in range(count):
                key=str(i)
                location="ipa_transitions/"+key
                sl=slice(int(ptr[i]),int(ptr[i+1]))
                pose=FrozenOpticalTransitions.geometry(S["atomic_numbers"][sl],S["positions"][sl],S["cell"][i],S["pbc"][i])
                if key not in rows:
                    check=_IndexedOpticalFrame.open(old[key])
                    if settings.field_vertices=="required" and "collective" not in old[key]:
                        raise ValueError(f"Missing microscopic response in retained row {i}")
                    if check.pose.shape!=pose.shape or not np.allclose(check.pose,pose,rtol=0.,atol=2.e-6):
                        raise ValueError(f"Existing optical row {i} has different geometry")
                    if driven is not None:check.collective.check_window(driven)
                    occupation(i,check)
                    preserve(location)
                    if "optical_symmetry" in f:
                        space=_EquilibriumSHG.read(f,i)
                        if space is not None:space.write(dest,i)
                    continue
                try:
                    if settings.shg_symmetry=="equilibrium":
                        if "rotations" not in items[key]:
                            raise ValueError("Fixed SHG symmetry needs the complete Cartesian rotations for this geometry")
                        _EquilibriumSHG(pose,items[key]["rotations"][:]).write(dest,i)
                    table,details=_compile_velocity_row(items[key],pose,settings)
                    if driven is not None:table.collective.check_window(driven)
                    occupation(i,table)
                    kind="thermal" if table.thermal is not None else "insulating" if table.gap>_IPA_DEG_EV else "legacy_carriers"
                    sizes[kind]+=1
                    index=kind!="legacy_carriers" and table.collective is None
                    table.write(dest,i,linewidth_strips=settings.strips if index else (),
                                limit_ev=settings.limit_ev)
                    if settings.shg_observation=="mesh-lg":
                        if "finite_grid_dc" not in details:
                            raise ValueError("Finite-mesh SHG labels need gapped periodic electrons")
                        ref=_optical_observation_metadata(f,i,"shg",inference=True)
                        if _shg_reference(ref.get("shg_energy_reference","ipa"))!="ipa":
                            raise ValueError("Finite length-gauge SHG needs an independent-particle reference")
                        if "labels/shg_spectrum" in f:
                            width=f["labels/shg_spectrum"].attrs.get("eta_ev",settings.eta_ev)
                            if not math.isclose(float(width),settings.eta_ev,rel_tol=1.e-7):
                                raise ValueError("Match the finite-grid SHG reference linewidth")
                        axis=np.asarray(f["grids/shg_energy"][:],float).reshape(-1) if "grids/shg_energy" in f else np.empty(0)
                        if len(axis) and (not np.isfinite(axis).all() or np.min(axis)<0.):
                            raise ValueError("Invalid SHG photon grid")
                        _SHGSampling.write(dest[location],table,settings.eta_ev,np.asarray(details["finite_grid_dc"]),axis)
                    meta.create_dataset(key,data=json.dumps(details,allow_nan=False,default=_checkpoint_safe))
                    dest[location].attrs.update(n_bands=details["levels"],n_occ=table.occupied)
                    del table
                except Exception as exc:
                    raise ValueError(f"Cannot compile electronic row {i}: {exc}") from exc
            # A structure archive may have no pre-existing band inputs. Do not
            # rely on filling inferred from a supervised band or Fermi label.
            el=dest.require_group("electronic")
            if "n_occupied" not in set(el.keys()):el.create_dataset("n_occupied",data=np.asarray(ranks,np.int64))
            if "electronic" not in f and len(set(spinors))==1:el.attrs["enable_soc"]=spinors[0]
            meta.create_dataset("spinors",data=np.asarray(spinors,bool))
        # Keep relative links rooted at the final directory. Reading an indexed
        # table validates both compressed physical data and all derived strips.
        with h5py.File(path,"r")as f:
            for key in sorted(rows if linked else keys,key=int):
                node=f["ipa_transitions/"+key]
                frame=_IndexedOpticalFrame.open(node)
                if "sampled_shg" in node:_SHGSampling.read(node,frame)
        if tuple(_source_identity(p) for p in (bundle,operators))!=before:
            raise ValueError("Source changed during optical compilation")
        os.link(path,out)
    return dict(output=str(out),rows=count,compiled=len(rows),storage=settings.storage,**sizes)


class _OpticalExportJob:
    """One CLI process keeps the GUI responsive and isolates global precision."""
    def __init__(self, args):
        self.log = tempfile.TemporaryFile(mode="w+b")
        self.destination = args[args.index("--out")+1]
        try:
            self.child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *args],
                                stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        except BaseException:
            self.log.close()
            raise

    def poll(self):
        status = self.child.poll()
        if status is None:
            return None
        try:
            if status:
                self.log.seek(max(0, self.log.seek(0,2)-4096))
                lines = self.log.read().decode("utf-8",errors="replace").strip().splitlines()
                raise RuntimeError(lines[-1][:800] if lines else f"Prediction exited with code {status}")
            if not Path(self.destination).is_file():
                raise FileNotFoundError(self.destination)
            return self.destination
        finally:
            self.log.close()


def _optical_input_summary(filename,*,preview_vertices=False):
    """Metadata only. The archive reader still verifies the frame on first use."""
    if not filename or not _is_hdf5_path(filename):return {}
    try:
        with h5py.File(Path(filename).expanduser(),"r") as f:
            if "structures/atom_ptr" not in f:return {}
            grids=f.get("velocity_grids",())
            first=next(iter(grids),None) if preview_vertices else None
            # A single metadata probe keeps automatic GUI preview O(1).
            # The compiler checks every row, including heterogeneous archives.
            info=dict(bundle=filename,rows=len(f["structures/atom_ptr"])-1,
                      frozen=len(f.get("ipa_transitions",())),grids=len(grids))
            if first is not None:
                if "response_vertices" in grids[first]:info["has_vertices"]=True
                if grids[first].attrs.get("schema")==_LocalizedOpticalGrid.schema:info["localized"]=True
            return info
    except (OSError,ValueError,TypeError,KeyError):
        return {}


def _refresh_ipa_status(owner,capability=None):
    panel=getattr(owner,"socket_panel",None)
    if not hasattr(panel,"prep_note"):return
    row=owner._ipa_summary=(capability or {}).get("optical_inputs",{})
    if capability is None:
        msg="Reading dataset metadata…"
    elif not row:
        msg="Optional for frozen electronic response. Choose a structure archive with velocity grids or localized matrices."
    elif row["rows"]>0 and row["frozen"]==row["rows"]:
        msg=f'Transition inputs found for all {row["rows"]:,} structures. Skip preparation unless the electronic grid changed.'
    elif row["frozen"]>0:
        msg=f'Transition inputs found for {row["frozen"]:,} of {row["rows"]:,} structures. Supply the missing electronic inputs to update.'
    elif row["grids"]>0:
        msg=f'Electronic inputs found for {row["grids"]:,} of {row["rows"]:,} structures. Prepare once for repeated training.'
    else:
        msg="No transition inputs found. For frozen optics, supply velocity grids or localized matrices."
    panel.prep_note(msg)


def _close_optical_form(owner,*,save=True):
    panel=getattr(owner,"socket_panel",None)
    d=getattr(owner,"_optical_dialog",None)
    if d is None or getattr(owner,"_optical_job",None) is not None:return
    if save and hasattr(d,"remember"):d.remember()
    owner._optical_dialog=None
    if hasattr(panel,"prep_toggle"):panel.prep_toggle(False)
    if hasattr(d,"deleteLater"):
        d.hide()
        d.deleteLater()
    else:d.destroy()


def _prep_toggle(owner):
    d=getattr(owner,"_optical_dialog",None)
    if getattr(d,"prepare",False) and getattr(owner,"_optical_job",None) is None:
        _close_optical_form(owner)
    else:owner._predict_spectra(prepare=True)


def _optical_dialog_spec(self,prepare):
    field="_optical_prep_settings" if prepare else "_optical_output_settings"
    current=getattr(self,field,{})
    gui=self._merged_gui_values()
    if prepare:
        groups,tip=_PREPARE_OPTICS_GROUPS,_PREPARE_OPTICS_HELP
        defaults={k:str(current.get(k,gui.get("dataset","") if k=="bundle" else d) or "")
                  for k,(_,_,d) in _PREPARE_OPTICS_FIELDS.items()}
        row=getattr(self,"_ipa_summary",{})
        if not current and row:
            defaults["bundle"]=row["bundle"]
            if row["grids"]:defaults["operators"]=row["bundle"]
            if row.get("has_vertices") or row.get("localized"):defaults["refinement"]="supplied"
            if 0<row["frozen"]<row["rows"]:defaults["coverage"]="update"
        watch=("refinement","occupations","strips","shg_quadrature","shg_observation","field_vertices","operator_frame","storage","coverage")
        inactive_for=_prepare_optics_inactive
    else:
        groups,tip=_OPTICAL_EXPORT_GROUPS,_OPTICAL_EXPORT_HELP
        defaults=_optical_export_defaults(gui,current)
        watch=("grid","channels","source")
        inactive_for=_optical_export_inactive
    return field,groups,tip,defaults,watch,inactive_for


def _run_optical_export(owner, values, confirm, status, later, *, prepare=False):
    if getattr(owner, "_optical_job", None) is not None:
        return
    try:
        if prepare and values.get("operator_frame")!="newton":
            values=dict(values,orbital_defect_ratio="0")
        argv = _prepare_optics_options(values)[1] if prepare else _optical_export_arguments(values)
        destination = argv[argv.index("--out")+1]
        if Path(destination).exists() and not confirm(destination):
            return
        owner._optical_job = _OpticalExportJob(argv)
    except Exception as error:
        status(("Check the inputs. " if prepare else "Check the export settings. ") + str(error), False)
        return
    if prepare:owner._optical_prep_settings=dict(values)
    else:owner._optical_output_settings=dict(values)
    status("Building electronic inputs…" if prepare else "Computing response…", True)
    def observe():
        try:
            path = owner._optical_job.poll()
        except Exception as error:
            owner._optical_job = None
            status(("Preparation failed. " if prepare else "Prediction failed. ") + str(error), False)
            return
        if path is None:
            later(170, observe)
        else:
            owner._optical_job = None
            status(("Select this archive in Training dataset to use the new inputs. " if prepare else "Saved ") + str(path),False)
    later(120, observe)


# Ordered, typed fields shared by both renderers. The registry supplies
# defaults, units, rules and help. Changing a filter never edits a control.
_DESKTOP_PATHS = (
    ("dataset", "Training dataset (HDF5)", "dataset"),
    ("base_ckpt", "Starting checkpoint (optional)", "checkpoint"),
    ("out_ckpt", "Output checkpoint", "save"),
    ("static_data", "Separate ground data", "data"),
    ("response_data", "Separate response data", "data"),
)
_RUN_ADVICE = "1  Choose a dataset   ·   2  Set the stage and training budget   ·   3  Review the run"
_FILE_TIP = "Choose HDF5 or expand the separate ground and response inputs."
_MODULE_TIP = "Filter modules to simplify the view. Hiding a module keeps its settings."
_STAGE_HELP = {
    "base": "Base fits energies, forces and mechanical labels. Start here for a new potential.",
    "response": "Response fits electronic and material properties with a frozen ground model.",
    "joint": "Joint updates both parts. Load a checkpoint to refine an existing model.",
    "full_chain": "Full Chain runs Base, Response and the Joint refinement stages in order.",
}
_JOINT_TIP = "Ground learning rate and PES protection apply to Joint. Fields marked Chain apply only to Full Chain."


def _desktop_training_fields():
    return (
        ("epochs", "Epochs", None), ("batch_size", "Batch size", None),
        ("lr", "Learning rate", None), ("lr_scheduler", "Schedule", ("flat", "cosine", "warmup-cosine")),
        ("device", "Device", ("auto", "cpu", "mps", "cuda", "mlx")),
        ("dtype", "Precision", ("float32", "float64")),
        ("cpu_threads", "CPU threads", ("auto", *map(str, range(1, _available_cpu_threads()+1)))),
        ("seed", "Random seed", None), ("val_fraction", "Validation fraction", None),
        ("r_max", "Cutoff (Å)", None), ("num_channels", "Channels", None),
        ("num_interactions", "Interactions", None), ("num_radial_basis", "Radial basis count", None),
        ("field_scale", "Field scale", None),
    )


def _desktop_advanced_fields():
    return (
        ("Loss and optimization", "Choose residual scales in the units of the labels.", (
            ("force_loss", "Force loss", ("mse","huber")), ("force_huber_delta", "Force Huber delta", None),
            ("stress_loss", "Stress loss", ("mse","huber")), ("stress_huber_delta", "Stress Huber delta", None),
            ("energy_huber_delta", "Energy Huber delta (0 = MSE)", None),
            ("force_residual_scale", "Force residual scale", None),
            ("stress_residual_scale", "Volume stress residual scale", None),
            ("sheet_stress_huber_delta", "Sheet stress Huber delta (N/m)", None),
            ("wire_stress_huber_delta", "Wire stress Huber delta (eV/Å)", None),
            ("weight_decay", "AdamW weight decay", None),
            ("ema_decay", "Validation EMA decay (0 = off)", None),
        )),
        ("Electronic and optical targets", "Set the gap convention and spectral error controls.", (
            ("gap_threshold_mode", "Zero-gap threshold mode", _GAP_THRESHOLD_MODES),
            ("gap_fixed_threshold", "Fixed zero-gap threshold", None),
            *((k, PARAMETER_INFO[k].title, None) for k in
              ("spectral_peak_loss_weight", "optical_sample_loss_cap", "bse_resonant_eta_ev")),
            _ELASTIC_GUI_FIELDS[-1],
        )),
        ("Elastic consistency", "Match the ion convention to the reference stiffness.", _ELASTIC_GUI_FIELDS[:-1]),
    )


def _desktop_joint_fields():
    return (
        *((key, PARAMETER_INFO[key].title, None) for key in
          ("joint_lr_ground_scale", "lr_ground", "joint_pes_anchor_multiplier")),
        ("joint_stages", "Chain · Joint stages", None), ("warmup_epochs", "Chain · Warmup epochs", None),
        ("lr_response_scale", "Chain · Response LR scale", None),
        ("w_dipole_final", "Chain · Final dipole weight", None),
        ("w_alpha_final", "Chain · Final alpha weight", None),
    )


def _tk_form(owner, rows):
    return [(label, getattr(owner, LEGACY_TK_VARIABLES[key]), "combo" if choices else "entry", choices)
            for key, label, choices in rows]


def _desktop_dataset_signature(fields, companion=None):
    """Invalidate a scan if the file, a symlink target or its companion was replaced."""
    canonical, static, response = (str(v or "").strip() for v in fields)
    companion = str(companion or "").strip()
    primary = canonical or static or response
    files = {}
    for name in filter(None, (primary, static, response, companion)):
        try:
            path = Path(name).expanduser().resolve()
        except (OSError, ValueError, RuntimeError):
            files[name] = None
            continue
        directory = path if path.is_dir() else path.parent
        extra = ("ground_2d.h5","prototype_holdout.jsonl")
        if directory == path:
            extra += ("responses.h5","mass_l1.h5")
        for entry in (path, *(directory / dep for dep in extra)):
            try:
                files[str(entry)] = _source_identity(entry)
            except (OSError, ValueError):
                files[str(entry)] = None
    return canonical, static, response, companion, tuple(files.items())


def _scan_training_data(signature, cache):
    """Run once off the event thread. Count supervised structures rather than tensor entries."""
    canonical, static, response, explicit, _ = signature
    if not (canonical or static or response):
        return {"ready":False, "signature":signature}
    result = cache.get(signature)
    if result is None:
        if canonical:
            companion = (explicit or response or static or None) if _m2d_file_kind(canonical) in ("ground","response") else None
            manifest = DatasetManifest.inspect(canonical, companion)
        else:
            manifest = DatasetManifest.inspect([static, response])
        result = dict(manifest.capability(), manifest=manifest, signature=signature,
                      optical_inputs=_optical_input_summary(canonical or response or static,preview_vertices=True))
        if len(cache) >= 8:
            cache.clear()
        cache[signature] = result
    return dict(result)


def _desktop_scan(signature, cache, callback):
    def scan():
        try:
            capability = _scan_training_data(signature, cache)
        except Exception as exc:
            callback({"ready":False, "signature":signature}, f"{type(exc).__name__}: {exc}")
        else:
            callback(capability, "")
    threading.Thread(target=scan, daemon=True).start()


def _desktop_modes(manifest, fields):
    canonical, static, response = fields
    stages = set(manifest.workflow_stages) if manifest and manifest.ready else set()
    ground = bool(stages.intersection({"ground","joint","full_chain","pretrain"}))
    excited = bool(stages.intersection({"response","joint","full_chain"}))
    # Separate inputs retain their historical roles. An HDF5 path by itself
    # says nothing about the presence of forces, energy or response targets.
    if not stages:
        # A teacher can supply labels for an otherwise unlabelled electronic frame.
        excited = bool(canonical or response)
    ground = ground and bool(canonical or static)
    excited = excited and bool(canonical or response)
    return dict(base=ground, response=excited, joint=ground and excited, full_chain=ground and excited,
                pretrain=False)


def _desktop_coverage(manifest):
    ranks = " / ".join(f"{d}D" for d in manifest.domains)
    def quantity(n, word):
        return f"{n:,} {word}" + ("s" if n != 1 else "")
    text = "   ·   ".join((quantity(manifest.structure_count, "structure"), ranks,
                           quantity(len(manifest.elements), "element"),
                           quantity(len(manifest.supervised_labels), "training target")))
    if manifest.zero_vacuum_sheet_count:
        count = manifest.zero_vacuum_sheet_count
        verb = "needs" if count == 1 else "need"
        text += f"\n{quantity(count, 'sheet')} {verb} vacuum padding for Ewald summation."
    if manifest.wavefunction_dim:
        text += f"   ·   Orbital dimension {manifest.wavefunction_dim}."
    return text


def _desktop_review(owner, mode):
    """Inspect the effective stage before anchor scaling. Never open checkpoints or start a run."""
    controller = owner._gui_controller
    manifest = controller.manifest
    if not manifest or not manifest.ready:
        return "Choose a training dataset and wait for the label scan."
    values = owner._merged_gui_values()
    names = {k:k.replace("_"," ") for k in manifest.supervised_labels}
    names.update(ipa_spectrum="IPA", optical_spectrum="RPA", bse_spectrum="BSE", shg="SHG", born_effective_charges="Born charges",
                 qp_direct_gap="QP direct gap", ipa_band_gap="IPA fundamental gap", ipa_direct_gap="IPA direct gap")
    labels = [f"{names[k]} ({manifest.label_count(k):,})" for k in manifest.supervised_labels]
    lines = [_desktop_coverage(manifest), "Available training labels", ", ".join(labels) or "None"]
    if values.get("dataset") and any(values.get(k) for k in ("static_data","response_data")):
        lines.append("The HDF5 dataset takes priority over separate files, except for companion data.")
    for stage in (("base","response","joint") if mode == "full_chain" else (mode,)):
        lines.extend(("", _STAGE_HELP.get(stage, stage.title())))
        cfg = _desktop_stage(owner, values, stage)
        errors = controller.registry.router.preflight(manifest, cfg, controller.resolve())
        if mode != "full_chain" and stage == "response" and not cfg.base_ckpt:
            errors.append("Select a trained checkpoint or run Base first to avoid a random frozen backbone.")
        try:
            optics = _ipa_training_mode(cfg)
        except ValueError:
            optics = "invalid"
        if (optics not in ("off","invalid") or _requires_band_features(cfg.model)) and stage != "base":
            if not cfg.base_ckpt or mode == "full_chain":
                errors.append("This optical route needs a checkpoint trained on bands.")
        if errors:
            lines.extend("Check · " + issue for issue in errors)
        lines.append(f"{cfg.device}  /  {cfg.model.dtype}   ·   batch {cfg.batch_size}")
        if stage != "base" and set(cfg.active_sockets or ()).intersection(_SPECTRUM_SOCKETS.values()):
            description = {"off":"Pole response · no band baseline","pretrain":"Independent-particle pretraining",
                           "residual":"Band baseline with a learned correction","joint_diff":"Differentiable band baseline"}
            lines.append("Optics   ·   " + description.get(optics, optics))
        if mode != "full_chain":
            lines.append(f"{cfg.epochs} epochs   ·   learning rate {cfg.lr:g}")
        modules = (controller.registry.router.spec(s).title for s in cfg.active_sockets or ())
        lines.append("Enabled modules   ·   " + ", ".join(modules))
        terms = [f"    {name}   {float(getattr(cfg,key)):g}" for key, name in _GUI_LOSS_FIELDS
                 if getattr(cfg,key,None) and float(getattr(cfg,key)) > 0.]
        if stage != "base":
            terms.extend(f"    {label}   {getattr(cfg,key):g}" for key,label in
                         (("w_band_hamiltonian","Band"),("w_epc","EPC"),("w_optical_ipa_pretrain","IPA"))
                         if getattr(cfg,key,None))
        lines.extend(["", "Main weights before scheduling", *(terms or ["None"])])
        if stage == "joint":
            lines.append(f"Joint PES multiplier {cfg.joint_pes_anchor_multiplier:g}")
    lines += ["", "Output  ·  " + str(values["out_ckpt"])]
    return "\n".join(lines)


def _desktop_stage(owner, values, mode):
    capability = owner._dataset_capability if hasattr(owner, "_dataset_capability") else owner._capability
    return TrainConfig(mode=mode, epochs=int(values["epochs"]), lr=float(values["lr"]),
                       base_ckpt=str(values["base_ckpt"]), out_ckpt=str(values["out_ckpt"]),
                       **_desktop_train_kwargs(owner._gui_controller, values, capability, owner._imported_train_payload, mode))


def _analysis_idle_figure(figure):
    """Place the title and the hint at a safe typographic distance in either frontend."""
    width, height = figure.get_size_inches()*72
    offset = min(.29, 14./max(1., height))
    short = width < 460
    heading = "Live analysis is ready" if width >= 220 else "Ready"
    figure.text(.5, .5+offset, heading, ha="center", va="center", color="#302C3C",
                fontsize=14 if short else 17, fontweight="bold")
    if height > 70:
        hint = ("Start training to view metrics." if short else
                "Start training to stream validation metrics, parity plots and physics residuals.")
        figure.text(.5, .5-offset, hint, ha="center", va="center", fontsize=10, color="#797386")
