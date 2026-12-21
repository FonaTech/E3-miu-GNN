

# Inference uses its own namespace in the v6 document. A fit window or a
# training weight must never change a requested spectrum at prediction time.
_OPTICAL_EXPORT_GROUPS = (
    ("Input", (
        ("checkpoint", "Trusted checkpoint", "open", ""),
        ("source", "Input type", ("HDF5 sample","Structure file"), "HDF5 sample"),
        ("input", "Structure or archive", "open", ""),
        ("sample_id", "Sample ID", "entry", ""),
        ("companion", "Companion HDF5", "open", ""),
        ("frame", "Frame index", "entry", "0"),
        ("out", "Output (.npz or .json)", "save", ""),
    )),
    ("Photon grid", (
        ("channels", "Channels", ("Automatic","IPA","IPA + RPA","IPA + RPA + BSE + SHG","RPA","BSE","SHG","RPA + BSE","RPA + SHG","BSE + SHG","RPA + BSE + SHG"), "Automatic"),
        ("grid","Energy grid",("Uniform","Archive per channel"),"Uniform"),
        ("min_ev","Start (eV)","entry","0"),
        ("max_ev","Stop (eV)","entry","5"),
        ("points","Number of points","entry","251"),
        ("device","Device",("auto","cpu","cuda","mps","mlx"),"auto"),
        ("inference_dtype","Solve precision",("Checkpoint","Float64"),"Checkpoint"),
        ("cpu_threads","CPU threads","entry","auto"),
    )),
    ("Observation", (
        ("rpa_interband_only", "RPA response", ("Automatic","Interband","Total"),"Automatic"),
        ("linear_retarded_eta_ev","IPA / RPA width (eV)","entry",""),
        ("bse_native_axis","BSE axis", ("Automatic","Native","Quasiparticle"),"Automatic"),
        ("bse_resonant_reference","Resonant BSE axis",("Automatic","Kernel","Direct","IPA"),"Automatic"),
        ("bse_resonant_eta_ev","BSE width (eV)","entry",""),
        ("shg_energy_reference","SHG reference", ("Automatic","IPA","BSE"),"Automatic"),
        ("shg_retarded_eta_ev","SHG pump width (eV)","entry",""),
        ("shg_observation_gain","SHG observation gain","entry",""),
        ("n_occupied","Occupied states","entry",""),
        ("fermi_ev","Chemical potential (eV)","entry",""),
    )),
)
_OPTICAL_EXPORT_FIELDS = {item[0]:item[1:] for _, group in _OPTICAL_EXPORT_GROUPS for item in group}
_OPTICAL_EXPORT_HELP = ("Blank fields follow the input or checkpoint. Zero BSE width gives the causal spectrum. "
                        "SHG pump width applies to continuum poles only. Use zero for the intrinsic response. "
                        "Gain scales only the observable. Frozen frames require a matching archive. "
                        "Float64 checks weak signals on CPU, CUDA or the MLX CPU stream.")


def _optical_export_defaults(gui, saved=None):
    values = {k:d for k, (_, _, d) in _OPTICAL_EXPORT_FIELDS.items()}
    values["input"] = str(gui.get("dataset") or "")
    sources = [str(gui.get(k) or "").strip() for k in ("out_ckpt","base_ckpt")]
    values["checkpoint"] = next((s for s in sources if s and Path(s).expanduser().is_file()), "")
    for k in ("cpu_threads","device"):
        if gui.get(k) not in (None,""):
            values[k] = str(gui[k])
    for k, v in (saved or {}).items():
        if k in values and v is not None:
            values[k] = str(v)
    return values


def _optical_export_inactive(values):
    hidden = ({"frame"} if values["source"] == "HDF5 sample" else {"sample_id","companion"})
    if values["grid"] != "Uniform":
        hidden.update(("min_ev","max_ev","points"))
    channels = values["channels"]
    if channels != "Automatic":
        hidden.update(key for key in values if key.startswith(("rpa_","bse_","shg_"))
                      and key.split("_",1)[0].upper() not in channels)
        if "IPA" not in channels and "RPA" not in channels:
            hidden.add("linear_retarded_eta_ev")
    return hidden


def _optical_export_arguments(values):
    """Emit an argv list without shell interpolation, for the running kernel."""
    v = {key:str(values.get(key, default)).strip() for key, (_,_,default) in _OPTICAL_EXPORT_FIELDS.items()}
    hidden = _optical_export_inactive(v)
    def entry(key):
        return "" if key in hidden else v[key]
    for key, (title, kind, _) in _OPTICAL_EXPORT_FIELDS.items():
        if isinstance(kind,tuple) and v[key] not in kind:
            raise ValueError(f"Invalid {title} selection")
    def path(key):
        if not v[key]:
            raise ValueError(f"Select {_OPTICAL_EXPORT_FIELDS[key][0].lower()}")
        p = Path(v[key]).expanduser().absolute()
        if key != "out" and not p.is_file():
            raise FileNotFoundError(str(p))
        return str(p)
    dest = Path(path("out"))
    if dest.suffix not in (".json",".npz") or dest.is_dir():
        raise ValueError("Choose an output file ending in .json or .npz")
    if dest.is_symlink() or any(dest.resolve()==Path(path(k)).resolve()
                                for k in ("checkpoint","input","companion") if entry(k)):
        raise ValueError("Choose a separate output file")
    _parse_cpu_threads(v["cpu_threads"])
    args = ["predict",path("checkpoint"),"--device",v["device"],"--cpu-threads",v["cpu_threads"],"--out",str(dest)]
    if v["inference_dtype"] != "Checkpoint":
        args.extend(("--inference-dtype",v["inference_dtype"].lower()))
    if v["source"]=="HDF5 sample":
        if not v["sample_id"]:
            raise ValueError("Enter a sample ID from the input archive")
        args.extend(("--bundle",path("input"),"--sample-id="+v["sample_id"]))
        if entry("companion"):
            args.extend(("--companion",path("companion")))
    else:
        args.extend(("--structure",path("input"),"--frame",str(int(v["frame"]))))
    if v["channels"]!="Automatic":
        for channel in v["channels"].lower().split(" + "):
            args.extend(("--observable",channel))
    if v["grid"]=="Uniform":
        lo,hi,n = float(v["min_ev"]),float(v["max_ev"]),int(v["points"])
        if not (0.<=lo<=hi and math.isfinite(hi) and n>=1 and (lo<hi or n==1)):
            raise ValueError("Use increasing, nonnegative photon energies or a single point")
        for key in ("min_ev","max_ev","points"):
            args.append("--"+key.replace("_","-")+"="+v[key])
    elif v["source"]=="HDF5 sample":
        args.append("--archive-photon-grids")
    else:
        raise ValueError("Archive grids require an HDF5 sample")
    for key, positive in (("rpa_interband_only","Interband"),("bse_native_axis","Native")):
        if entry(key) and entry(key)!="Automatic":
            args.append(("--" if entry(key)==positive else "--no-")+key.replace("_","-"))
    if entry("bse_resonant_reference") and entry("bse_resonant_reference")!="Automatic":
        args.extend(("--bse-resonant-reference",_bse_reference(entry("bse_resonant_reference"))))
    if entry("shg_energy_reference") and entry("shg_energy_reference")!="Automatic":
        args.extend(("--shg-energy-reference",entry("shg_energy_reference").lower()))
    for key, parse in (("bse_resonant_eta_ev",_bse_eta),("shg_retarded_eta_ev",_shg_pump_eta),
                       ("linear_retarded_eta_ev",_linear_eta),
                       ("shg_observation_gain",_observation_gain),
                       ("n_occupied",int),("fermi_ev",float)):
        if entry(key):
            result = parse(entry(key))
            if not math.isfinite(result) or (key=="n_occupied" and result<1):
                raise ValueError(f"Invalid {_OPTICAL_EXPORT_FIELDS[key][0]}")
            args.append("--"+key.replace("_","-")+"="+str(result))
    return args


# Offline electronic inputs. This namespace never changes a training weight,
# inference grid, live Hamiltonian or the occupation policy in a checkpoint.
_PREPARE_OPTICS_GROUPS = (
    ("Files", (
        ("bundle","Structures (HDF5)","open",""),
        ("operators","Electronic data (HDF5)","open",""),
        ("out","New archive (HDF5)","save",""),
        ("operator_frame","Electronic operators",("input","corrected","newton"),"input"),
        ("storage","Original data",("copy","link"),"copy"),
        ("coverage","Structures to build",("complete","update"),"complete"),
        ("field_vertices","Microscopic response",("auto","required","ignore"),"auto"),
    )),
    ("Integration", (
        ("refinement","k-point rule",("cells","mesh","supplied"),"cells"),
        ("target_mesh","k mesh","entry","source"),
        ("orders","Radial, angular orders","entry","6,4"),
        ("occupations","Fermi statistics",("unresolved","all","legacy"),"unresolved"),
        ("kbt_ev","kBT (eV)","entry",str(_IPA_KBT_EV)),
        ("shg_quadrature","Insulating SHG",("ward","product"),"ward"),
    )),
    ("Resolution", (
        ("eta_ev","Linewidth (eV)","entry","0.08"),
        ("orbital_defect_ratio","Orbital limit × linewidth","entry","0"),
        ("strips","Indexed widths (eV)","entry","auto"),
        ("limit_ev","Index limit (eV)","entry","12"),
        ("chunk","k points per tile","entry","8"),
        ("shg_symmetry","SHG symmetry",("grid","equilibrium"),"grid"),
        ("shg_observation","SHG labels",("material","mesh-lg"),"material"),
    )),
)
_OPTICAL_PREP_TIPS=(
    "For RPA and SHG use velocity grids or localized matrices. For localized data choose Uniform grid "
    "or Keep supplied k points. For microscopic response keep the supplied k points.",
    "Adaptive cells refine possible band crossings. For the mesh, use source, N or Nx,Ny,Nz. "
    "Thermal integration uses kBT for occupations. Check convergence on a finer grid.",
    "Widths accept auto, off or a list. Fixed symmetry needs point operations. "
    "Choose Finite mesh only for labels from these exact orbitals, k points and linewidth.",
)

def _prep_widget_caption(key,item):
    descriptions={
        "input":"As supplied",
        "corrected":"Apply static correction",
        "newton":"Apply orbital Newton step",
        "grid":"Electronic grid only",
        "equilibrium":"Fixed point group",
        "material":"Material response",
        "mesh-lg":"Finite mesh (length gauge)",
        "copy":"Copy",
        "link":"Link",
        "complete":"All structures",
        "update":"Supplied rows only",
        "auto":"Include when supplied",
        "required":"Require for every row",
        "ignore":"Skip new vertices",
        "cells":"Adaptive cells",
        "mesh":"Uniform k-point grid",
        "supplied":"Keep supplied k points",
        "unresolved":"Thermal if gap unresolved",
        "all":"Always thermal",
        "legacy":"Legacy fallback",
        "ward":"Ward",
        "product":"Product",
    }
    return descriptions.get(item,item) if key in _PREPARE_OPTICS_FIELDS else item

_PREPARE_OPTICS_HELP=_OPTICAL_PREP_TIPS[0]
_PREPARE_OPTICS_FIELDS={v[0]:v[1:] for _,items in _PREPARE_OPTICS_GROUPS for v in items}


def _prepare_optics_parser(subparsers=None):
    description="Prepare reusable RPA and SHG inputs from velocity grids or localized matrices. For localized data use --refinement mesh or supplied. The Newton option reads a saved orbital step."
    ap=(subparsers.add_parser("prepare-optics",help=description,description=description)
        if subparsers is not None else argparse.ArgumentParser(prog="prepare-optics"))
    for name,(title,kind,default) in _PREPARE_OPTICS_FIELDS.items():
        options={"required":True} if kind in ("open","save") else {"default":default}
        if isinstance(kind,tuple):options.update(choices=kind)
        if name=="orbital_defect_ratio":
            title="For --operator-frame newton, require a saved posterior and cap the global energy defect in units of --eta-ev (0 disables)"
        ap.add_argument("--"+name.replace("_","-"),help=title,**options)
    return ap


def _vertex_advice(v):
    if (v["refinement"]!="supplied" or v["occupations"]=="all" or v["shg_observation"]!="material"
            or v["strips"].strip() not in ("auto","off")):
        return ("Microscopic response needs Keep supplied k points, insulating occupations, "
                "Material response, and indexed widths set to auto or off.")
    return ""

def _preparation_advice(v):
    if v.get("field_vertices")=="required":return _vertex_advice(v)
    if v["shg_observation"]=="mesh-lg":
        if v["refinement"]!="supplied" or v["shg_quadrature"]!="ward" or v["occupations"]=="all":
            return ("Finite mesh needs the supplied k points. In Integration choose Keep supplied k points, "
                    "Thermal if gap unresolved, and Ward. Use the reference linewidth.")
    return ""


def _preparation_hint(v, page):
    issue=_preparation_advice(v)
    if issue:return issue
    if page==2 and v["operator_frame"]=="newton":
        return ("A positive defect limit checks all orbital energies against the saved final Fock matrix. "
                "Use 0 to skip. Rebuild all rows to apply this check.")
    if page==0:
        if v["operator_frame"]=="newton":
            return ("Supply a saved orbital Newton step and both k derivatives of its correction. "
                    "This step reads the electronic solution. It does not run a new SCF calculation.")
        if v["operator_frame"]=="corrected":
            return ("Use a static correction prepared for this exact velocity grid. "
                    "Supply the correction and its first and second k derivatives in the parent basis.")
        if v["field_vertices"]=="required":
            return "Every structure needs matching response vertices. Retain the original electronic mesh."
        if v["storage"]=="link":
            return "Linked archives require the original structures at their saved location. Choose Copy for a portable dataset."
        if v["coverage"]=="update":
            return "Only structures with new electronic data are rebuilt. The remaining structures need existing transition data."
    return _OPTICAL_PREP_TIPS[page]


def _prepare_optics_inactive(values):
    skip=set()
    if values["refinement"]!="cells":skip.add("orders")
    if values["refinement"]=="supplied":skip.add("target_mesh")
    if values["occupations"]=="legacy":skip.add("kbt_ev")
    if values["strips"].strip()=="off":skip.add("limit_ev")
    if values["operator_frame"]!="newton":skip.add("orbital_defect_ratio")
    return skip


def _prepare_optics_options(values):
    v={k:str(values.get(k,d)).strip() for k,(_,_,d) in _PREPARE_OPTICS_FIELDS.items()}
    if v["operator_frame"]!="newton" and float(v["orbital_defect_ratio"])!=0.:
        raise ValueError("The orbital defect check needs the orbital Newton frame")
    for k in _prepare_optics_inactive(v):
        v[k]=_PREPARE_OPTICS_FIELDS[k][2]
    for k,(title,kind,_) in _PREPARE_OPTICS_FIELDS.items():
        if isinstance(kind,tuple) and v[k] not in kind:raise ValueError("Invalid "+title)
        if kind in ("open","save"):
            if not v[k]:raise ValueError("Select "+title)
            p=Path(v[k]).expanduser().absolute()
            if kind=="open" and not p.is_file():raise FileNotFoundError(p)
            if kind=="save":
                if p.suffix.lower() not in (".h5",".hdf5"):raise ValueError("Choose an .h5 or .hdf5 output")
                if p.exists() or p.is_symlink():raise FileExistsError("Use a new output path")
            v[k]=str(p)
    eta,t,limit=map(float,(v["eta_ev"],v["kbt_ev"],v["limit_ev"]))
    ratio=float(v["orbital_defect_ratio"])
    if not 0.<=ratio<float("inf") or (ratio and not 0.<ratio*eta<float("inf")):
        raise ValueError("Max orbital defect / linewidth must be finite and nonnegative")
    chunk=int(v["chunk"])
    if chunk<1 or not all(0.<a<float("inf") for a in (eta,t,limit)):
        raise ValueError("Use positive finite energies and at least one k point per tile")
    orders=tuple(int(s) for s in v["orders"].split(","))
    if len(orders)!=2 or min(orders)<2:raise ValueError("Supply two orders of at least 2")
    mesh=None
    if v["target_mesh"]!="source":
        a=tuple(map(int,v["target_mesh"].split(",")))
        mesh=_ipa_mesh_key(a[0] if len(a)==1 else a)
    widths=v["strips"]
    strips=(() if widths=="off" else tuple(eta*i for i in (.75,1.5,3.)) if widths=="auto"
            else tuple(sorted(set(float(s) for s in widths.split(",")))))
    if not all(eta*math.exp(-2.)<=x<float("inf") and limit<=16384*x*_IPA_JET_STEP for x in strips):
        raise ValueError("Recheck fast widths, reference linewidth and upper photon energy")
    issue=_preparation_advice(v)
    if issue:raise ValueError(issue)
    args=SimpleNamespace(**v)
    args.target_mesh,args.orders,args.strips=mesh,orders,strips
    args.orbital_defect_ratio=ratio
    args.index_mode=widths
    args.eta_ev,args.kbt_ev,args.limit_ev,args.chunk=eta,t,limit,chunk
    return args,["prepare-optics",*(s for k,val in v.items() for s in ("--"+k.replace("_","-"),val))]


def _velocity_grid_hash(node,chunk,cache):
    a=node.attrs
    provenance=str(a["source_sha256"])
    local,spinor=bool(a["local_commutator"]),bool(a["spinor"])
    n,mesh=a["occupied"],_ipa_mesh_key(a["mesh"])
    summary=hashlib.sha256(b"e3mu-velocity-grid-v1")
    summary.update(repr((provenance,local,spinor,int(n),mesh)).encode())
    # The k.p optimizer revisits the same few k stars. Avoid repeatedly
    # decompressing a small source, with a strict byte budget for all axes.
    cached={}
    budget=(64<<20) if cache else 0
    for name in ("pose","energies","hbar_velocity","velocity_derivative","connection_curvature","k_fractional",
                 "weights","rotations","edge_witness"):
        if name in node:
            ds=node[name]
            if ds.ndim<1 or ds.dtype.kind not in "iufc":raise ValueError("Expected numeric "+name)
            summary.update(repr((name,ds.shape,ds.dtype.str)).encode())
            if name in ("hbar_velocity","velocity_derivative") and ds.nbytes<=budget:
                cached[name]=np.ascontiguousarray(ds[:])
                budget-=ds.nbytes
                summary.update(cached[name])
            else:
                for start in range(0,len(ds),chunk):
                    summary.update(np.ascontiguousarray(ds[start:start+chunk]))
    return summary,cached


def optical_velocity_fingerprint(node):
    """Digest for correction/parent_sha256. Does not read the correction itself."""
    return _velocity_grid_hash(node,8,False)[0].hexdigest()


def _orbital_hermitian(x,shape):
    b=np.asarray(x)
    if (b.shape!=shape or b.dtype.kind not in "fc" or not np.isfinite(b).all()
            or not np.allclose(b,b.swapaxes(-2,-1).conj(),rtol=1.e-10,atol=1.e-11)):
        raise ValueError("Invalid non-Hermitian electronic response")
    return .5*(b+b.swapaxes(-2,-1).conj())


def _orbital_metric_dot(x,y,w):
    return float(np.einsum("k,kij,kij->",w,x.conj(),y).real)


def _orbital_layout(shape,occupied,weights):
    if (len(shape)!=3 or not shape[0] or shape[1]!=shape[2] or not 0<occupied<shape[1]
            or isinstance(occupied,(bool,np.bool_)) or not isinstance(occupied,(int,np.integer))):
        raise ValueError("Use a fixed-rank insulating bundle in orthonormal parent frames")
    n=shape[0]
    w=np.ones(n)/n if weights is None else np.asarray(weights)
    if (w.shape!=(n,) or w.dtype.kind not in "iuf" or not np.isfinite(w).all() or
            np.min(w)<=0. or abs(math.fsum(w)-1.)>1.e-10):
        raise ValueError("Supply positive, normalized k weights")
    return w.astype(float,copy=False)


@dataclass(frozen=True)
class OpticalOrbitalStep:
    """Static, offline correction in the orthonormal parent Bloch frames.

    The first occupied columns at each k define the reference projector P.
    fock[k] is F[P] in eV. potential(dP) is the variation of this same
    operator, including spin multiplicities, k weights and inter-k coupling.
    The tangent dP is Hermitian and has unit occupation per filled state.
    The real-linear map may include nonlocal exchange. Supply no spectra.
    The two covariant derivatives and any response vertices must be
    regenerated consistently with the returned Hamiltonian. A small linear
    residual certifies the solve, not convergence of a self-consistent state.
    """
    fock: np.ndarray
    rotation: np.ndarray
    operator: np.ndarray
    weights: np.ndarray
    iterations: int

    @classmethod
    def solve(cls,fock,occupied,potential,*,weights=None,rtol=1.e-10,maxiter=64):
        a=np.asarray(fock)
        w=_orbital_layout(a.shape,occupied,weights)
        if not 0<rtol<=1.e-8 or maxiter<1:
            raise ValueError("Use a positive tolerance up to 1e-8 and at least one iteration")
        if a.dtype.kind not in "fc":raise ValueError("Provide floating point Fock matrices")
        a=_orbital_hermitian(a.astype(np.result_type(a,np.float64),copy=False),a.shape)
        o=occupied
        high,low=a[:,o:,o:],a[:,:o,:o]
        v,V=np.linalg.eigh(high)
        h,U=np.linalg.eigh(low)
        D=v[:,:,None]-h[:,None,:]
        if D.min()<=1.e-10:
            raise ValueError("Occupied and empty blocks cross. Resolve the reference occupation first")
        def prec(x):return V@((V.conj().swapaxes(-2,-1)@x@U)/D)@U.conj().swapaxes(-2,-1)
        def dot(x,y):return _orbital_metric_dot(x,y,w)
        def action(x):
            t=np.zeros(a.shape,dtype=x.dtype)
            t[:,o:,:o]=x
            t[:,:o,o:]=x.swapaxes(-2,-1).conj()
            # Integral screening often uses an absolute threshold. Acting
            # on a vanishing CG search direction can discard the full
            # induced field. Use real linearity also on the residual check.
            scale=math.sqrt(2.*dot(x,x))
            if scale==0.:return t
            return _orbital_hermitian(potential(t/scale),a.shape)*scale
        def mat(x,g):return high@x-x@low+g[:,o:,:o]
        b=-a[:,o:,:o]
        x=np.zeros_like(b)
        largest=float(np.max(np.abs(b)))
        if largest==0.:return cls(a,x,a.copy(),w,0)
        b=b/largest
        norm=math.sqrt(dot(b,b))
        b=b/norm
        scale=norm*largest
        r=b
        p=prec(r)
        rz=dot(r,p)
        tol=rtol
        for it in range(1,int(maxiter)+1):
            image=mat(p,action(p))
            curvature=dot(p,image)
            if not curvature>0.:raise ValueError("Indefinite orbital Hessian along the response direction")
            step=rz/curvature
            x=x+step*p
            r=r-step*image
            if dot(r,r)<=tol*tol:
                g=action(x)
                r=b-mat(x,g)
                if dot(r,r)<=tol*tol:
                    return cls(a,x*scale,a+g*scale,w,it)
                p=prec(r)
                rz=dot(r,p)
                continue
            z=prec(r)
            nz=dot(r,z)
            p=z+(nz/rz)*p
            rz=nz
        raise ValueError("Orbital Newton equation did not converge within maxiter")

    @classmethod
    def converge(cls,levels,occupied,electronic,*,defect_ev,weights=None,max_steps=8,rtol=1.e-10,maxiter=64):
        """Refine a fixed-rank insulating projector in the provider's orthonormal basis.

        electronic(U,e) returns F[P] and the action dF on dP, both in the CURRENT
        basis U, where P fills the first occupied columns of U. U maps this basis
        to the original one. The action may couple all k points. Build derivatives
        and optical vertices only after convergence. Write the final step on
        parent_levels in parent_basis. Use basis and energies for its vertices.
        This is an offline electronic operation shared by Torch and MLX.
        """
        e=np.asarray(levels)
        if (e.ndim!=2 or e.dtype.kind!="f" or not np.isfinite(e).all()
                or not 0.<defect_ev<float("inf") or isinstance(max_steps,(bool,np.bool_))
                or not isinstance(max_steps,(int,np.integer)) or max_steps<1):
            raise ValueError("Supply finite k-by-band energies, a positive eV tolerance and a step budget")
        shape=(*e.shape,e.shape[-1])
        o=occupied
        w=_orbital_layout(shape,o,weights)
        if np.min(e[:,o:])-np.max(e[:,:o])<=_IPA_DEG_EV:
            raise ValueError("Resolve the global insulating occupation before orbital refinement")
        U=np.broadcast_to(np.eye(e.shape[1]),shape)
        f,apply=electronic(U,e)
        history=[]
        for _ in range(max_steps):
            step=cls.solve(_orbital_hermitian(f,shape),o,apply,weights=w,rtol=rtol,maxiter=maxiter)
            values,V=np.linalg.eigh(step.operator)
            if np.min(values[:,o])-np.max(values[:,o-1])<=_IPA_DEG_EV:
                raise ValueError("Orbital refinement closed the indirect gap. Recompute occupations")
            W=U@V
            # The next Fock evaluation also starts the next step. Release the
            # old response closure before building the next functional.
            del f,apply
            f,apply=electronic(W,values)
            f=_orbital_hermitian(f,shape)
            stats=step.diagnostics()
            stats["posterior_ev"]=math.sqrt(_orbital_metric_dot(f[:,o:,:o],f[:,o:,:o],w))
            bounds=cls._defect_bounds(f-values[:,:,None]*np.eye(values.shape[1]),values,o)
            cls._finish_defect(stats,bounds)
            history.append(stats)
            if stats["defect_ev"]<=defect_ev and stats["gap_lower_ev"]>_IPA_DEG_EV:
                return dict(step=step,parent_levels=e,parent_basis=U,energies=values,basis=W,
                            posterior=V@f@V.swapaxes(-2,-1).conj(),history=tuple(history))
            U,e=W,values
        raise ValueError(f"Orbital refinement failed after {max_steps} steps. "
                         f"Defect {stats['defect_ev']:.5g} eV, gap bound {stats['gap_lower_ev']:.5g} eV")

    @staticmethod
    def _defect_bounds(delta,e,o):
        # A single energy zero cancels. Distinct k-dependent offsets can alter
        # the indirect gap. Reduce extrema across all tiles before subtracting.
        d=np.linalg.eigvalsh(delta)
        return (float(d[:,0].min()),float(-d[:,-1].max()),
                float(-e[:,o-1].max()),float(e[:,o].min()))

    @classmethod
    def _finish_defect(cls,stats,bounds):
        # Weyl's inequality bounds every change of a level difference.
        # The bound does not certify optical matrix elements or the final SCF.
        lo,neg_hi,neg_vbm,cbm=bounds
        span=-neg_hi-lo
        stats.update(operator_span_ev=span,defect_ev=max(span,stats["posterior_ev"]),
                     gap_lower_ev=cbm+neg_vbm-span)
        cls._validate(stats)

    def diagnostics(self,posterior=None):
        """Report k-weighted occupied-empty residuals in eV in distinct frames."""
        result=self._residuals(posterior)
        self._validate(result)
        return result

    @staticmethod
    def _validate(s):
        if (not all(np.isfinite(y) for y in s.values()) or
                s["linear_residual_ev"]>max(1.e-12,1.001e-8*s["initial_ev"])):
            raise ValueError("Inconsistent orbital Newton equation")

    def _residuals(self,posterior,*,bounds=None):
        x,w=self.rotation,self.weights
        o=x.shape[-1]
        a=self.fock
        norm=lambda t:math.sqrt(_orbital_metric_dot(t,t,w))
        r=self.operator[:,o:,:o]+a[:,o:,o:]@x-x@a[:,:o,:o]
        before=norm(a[:,o:,:o])
        err=norm(r)
        values=dict(initial_ev=before,linear_residual_ev=err,step=norm(x),iterations=self.iterations)
        if posterior is not None:
            # F[P_new] must be supplied in the original parent gauge.
            b=_orbital_hermitian(posterior,a.shape)
            e,z=np.linalg.eigh(self.operator)
            values["posterior_ev"]=norm(z[:,:,o:].conj().swapaxes(-2,-1)@b@z[:,:,:o])
            if bounds is not None:
                bounds.append(self._defect_bounds(b-self.operator,e,o))
        return values

    def write(self,node,delta_velocity,delta_derivative,*,source_sha256,posterior=None,edge_witness=None):
        """Save the correction and both of its covariant k derivatives.

        Derivative differences must use the parent gauge, before rotating
        to the eigenstates of operator. Return the fingerprint for binding
        the new vertex set. Optional posterior is F[P_new] in that gauge.
        """
        a=node.attrs
        n,b,b1=self.operator.shape
        o=a["occupied"]
        w=_orbital_layout((n,b,b1),o,node["weights"][:] if "weights" in node else None)
        if (self.rotation.shape!=(n,b-o,o) or not np.allclose(w,self.weights,rtol=1.e-12,atol=0.)
                or not re.fullmatch("[0-9a-f]{64}",source_sha256) or not a["time_reversal"]
                or "velocity_derivative" not in node or node["energies"].shape!=(n,b)
                or "correction" in node or ("edge_witness" in node and edge_witness is None)):
            raise ValueError("Check the parent gauge, filling, edge witness and covariant derivatives")
        d1=_orbital_hermitian(delta_velocity,(n,3,b,b))
        d2=_orbital_hermitian(delta_derivative,(n,3,3,b,b))
        self.diagnostics(posterior)
        H=self.operator-np.eye(b)[None]*node["energies"][:][:,:,None]
        origin=optical_velocity_fingerprint(node)
        c=node.create_group("correction")
        try:
            c.attrs.update(schema="e3mu-static-correction-v1",units="eV,angstrom",basis="parent eigenstates",
                           time_reversal=True,source_sha256=source_sha256,parent_sha256=origin)
            for name,mat in (("delta_h",H),("delta_hbar_velocity",d1),("delta_velocity_derivative",d2),
                             ("edge_witness",edge_witness)):
                if mat is not None:c.create_dataset(name,data=mat,compression="gzip",shuffle=True)
            q=c.create_group("orbital_step")
            q.attrs.update(schema="e3mu-orbital-step-v1",iterations=int(self.iterations))
            for name,mat in (("fock",self.fock),("rotation",self.rotation),("posterior",posterior)):
                if mat is not None:q.create_dataset(name,data=mat,compression="gzip",shuffle=True)
            md=_velocity_grid_hash(node,8,False)[0]
            _optical_correction_origin(c,md)
            for item in (H,d1,d2):
                part=_correction_digest(item)
                part.update(np.ascontiguousarray(item))
                md.update(part.digest())
            q.attrs["sha256"]=self._seal(q,md.hexdigest())
            return md.hexdigest()
        except Exception:
            del node["correction"]
            raise

    @staticmethod
    def _seal(q,operators):
        h=hashlib.sha256(f'orbital-step:{operators}:{int(q.attrs["iterations"])}'.encode())
        for key in ("fock","rotation","posterior"):
            if key in q:
                ds=q[key]
                part=_correction_digest(ds)
                for i in range(0,len(ds),8):part.update(np.ascontiguousarray(ds[i:i+8]))
                h.update(key.encode()+part.digest())
        return h.hexdigest()

    @classmethod
    def _read(cls,node,c,operators,*,limit_ev=0.):
        q=c.get("orbital_step")
        if q is None or q.attrs.get("schema")!="e3mu-orbital-step-v1":
            raise ValueError("Select an archive with an orbital Newton step")
        shape=c["delta_h"].shape
        n,b,_=shape
        o=node.attrs["occupied"]
        w=_orbital_layout(shape,o,node["weights"][:] if "weights"in node else None)
        if ("fock"not in q or q["fock"].shape!=shape or "rotation"not in q or
                q["rotation"].shape!=(n,b-o,o) or ("posterior"in q and q["posterior"].shape!=shape)
                or q.attrs.get("iterations",-1)<0 or q.attrs.get("sha256")!=cls._seal(q,operators)):
            raise ValueError("Stale or corrupt orbital step")
        if limit_ev and "posterior" not in q:
            raise ValueError("The orbital defect check needs the final Fock matrix (posterior)")
        bounds=[] if limit_ev else None
        # The only certificate data needed on re-open are these norms.
        # Reuse the velocity tiling budget even for very long k grids.
        acc={}
        tile=max(1,(32<<20)//(16*b*b*6))
        for i in range(0,n,tile):
            s=slice(i,i+tile)
            a=q["fock"][s]
            z=c["delta_h"][s]+np.eye(b)[None]*node["energies"][s][:,:,None]
            step=cls(_orbital_hermitian(a,a.shape),q["rotation"][s],z,w[s],int(q.attrs["iterations"]))
            stats=step._residuals(q["posterior"][s] if "posterior"in q else None,bounds=bounds)
            for k,value in stats.items():
                if k!="iterations":acc[k]=math.hypot(acc.get(k,0.),value)
        cls._validate(acc)
        if limit_ev:
            cls._finish_defect(acc,map(min,zip(*bounds)))
            acc["limit_ev"]=limit_ev
            if acc["defect_ev"]>limit_ev or acc["gap_lower_ev"]<=_IPA_DEG_EV:
                raise ValueError(f"Orbital defect {acc['defect_ev']:.5g} eV, limit {limit_ev:.5g} eV, "
                                 f"gap bound {acc['gap_lower_ev']:.5g} eV. Refine the electronic input")
        return dict(acc,iterations=int(q.attrs["iterations"]))


def _correction_digest(d):
    return hashlib.sha256(repr((d.shape,d.dtype.str)).encode())


def _optical_correction_origin(c,summary):
    summary.update(b"e3mu-static-correction-v1"+str(c.attrs["source_sha256"]).encode())
    if "edge_witness" in c:_hash_optical_arrays(summary,(c["edge_witness"][:],))


def _optical_operator_update(e,v,w,delta,d1,d2,*,k_fractional=None,connection_curvature=None):
    """One static Hermitian perturbation in the input eigenframe.

    D is the Cartesian covariant derivative in that frame. Differentiate
    before diagonalizing. Differentiating only eigenvalues would erase
    interband currents. An arbitrary rotation inside a degenerate eigenspace
    must act on all three operators, including the contact vertex.
    """
    def matrix(x,shape):
        x=np.asarray(x)
        if x.shape!=shape or x.dtype.kind not in "fc" or not np.isfinite(x).all():
            raise ValueError("Invalid matrix shape, dtype or nonfinite electronic correction")
        y=x.conj().swapaxes(-1,-2)
        norm=np.maximum(1.,np.amax(abs(x),axis=(-2,-1)))
        if np.any(np.amax(abs(x-y),axis=(-2,-1))>1.e-7*norm):
            raise ValueError("Non-Hermitian operator in the electronic correction")
        return (x+y)*.5
    if e.ndim!=2 or not e.size or not np.isfinite(e).all() or np.any(np.diff(e,axis=1)<-1.e-10):
        raise ValueError("A static correction needs ordered input eigenvalues")
    k,b=e.shape
    H=matrix(delta,(k,b,b)).astype(np.complex128,copy=True)
    H[:,np.arange(b),np.arange(b)]+=e
    levels,U=np.linalg.eigh(H)
    Udag=U.conj().swapaxes(1,2)[:,None]
    def rotate(a,d,axes):
        shape=(k,*axes,b,b)
        y=np.asarray(matrix(a,shape),np.complex128)+matrix(d,shape)
        return (Udag@y.reshape(k,-1,b,b)@U[:,None]).reshape(shape)
    velocity=rotate(v,d1,(3,))
    if k_fractional is not None:
        # On a time-reversal invariant k point, the group velocity of
        # an isolated band vanishes. The whole velocity block at a crossing
        # must survive, including a rotated Kramers pair.
        frac=np.asarray(k_fractional,dtype=float)
        if frac.shape!=(k,3) or not np.isfinite(frac).all():
            raise ValueError("Invalid fractional wave vectors")
        trim=np.all(abs(2.*frac-np.rint(2.*frac))<=1.e-12,axis=-1)
        if np.any(trim):
            isolated=np.broadcast_to(trim[:,None],(k,b)).copy()
            split=np.diff(levels,axis=1)>_IPA_DEG_EV
            isolated[:,:-1]&=split
            isolated[:,1:]&=split
            i,j=np.nonzero(isolated)
            diag=velocity[i,:,j,j]
            scale=np.maximum(1.,np.amax(abs(velocity),axis=(-1,-2)))
            if np.any(abs(diag)>1.e-6*scale[i]):
                raise ValueError("Broken time reversal in an isolated band velocity")
            velocity[i,:,j,j]=0.
    result=levels,velocity,rotate(w,d2,(3,3))
    if connection_curvature is None:return result
    x=matrix(connection_curvature,(k,3,3,b,b))
    _verify_optical_curvature(e,w,x)
    return (*result,Udag[:,None]@x@U[:,None,None])


@contextmanager
def _optical_operator_grid(node,settings,levels,V,W,summary,opt,details):
    """Offline, shared by all engines. Never infer a correction from labels."""
    from contextlib import ExitStack
    if settings.operator_frame=="input":
        yield levels,V,W
        return
    c=node.get("correction")
    if c is None or W is None:
        raise ValueError("Corrected inputs need an explicit velocity derivative and a complete correction group")
    a=c.attrs
    parent=summary.hexdigest()
    origin=str(a.get("source_sha256",""))
    if (a.get("schema")!="e3mu-static-correction-v1" or a.get("units")!="eV,angstrom"
            or a.get("basis")!="parent eigenstates" or a.get("parent_sha256")!=parent
            or not re.fullmatch("[0-9a-f]{64}",origin)
            or not isinstance(a.get("time_reversal"),(bool,np.bool_)) or not a["time_reversal"]):
        raise ValueError("Check the correction fingerprint, units, parent gauge and time reversal")
    if "edge_witness" in opt and "edge_witness" not in c:
        raise ValueError("Recompute the edge witness after an operator change")
    if "edge_witness" in c:opt["edge_witness"]=c["edge_witness"][:]
    _optical_correction_origin(c,summary)
    if levels.ndim!=2 or not levels.size or levels.dtype.kind!="f":
        raise ValueError("Expected a real k-by-band array")
    nk,nb=levels.shape
    dv,dw=(nk,3,nb,nb),(nk,3,3,nb,nb)
    updates=[]
    for key,shape in (("delta_h",(nk,nb,nb)),("delta_hbar_velocity",dv),("delta_velocity_derivative",dw)):
        if key not in c or c[key].shape!=shape or c[key].dtype.kind not in "fc":
            raise ValueError("Missing or malformed "+key)
        updates.append(c[key])
    if V.shape!=dv or W.shape!=dw:raise ValueError("Electronic derivative shape mismatch")
    # Separate digests keep fingerprints independent of the tile size.
    digests=[_correction_digest(d) for d in updates]
    curv=opt.get("connection_curvature")
    size=(12 if curv is None else 21)*nk*nb*nb*16
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        store=None
        if size>64<<20:store=stack.enter_context(h5py.File(Path(tmp)/"operators.h5","x"))
        def allocate(name,shape):
            return (np.empty(shape,np.complex128) if store is None
                    else store.create_dataset(name,shape=shape,dtype=np.complex128))
        v,w=allocate("v",dv),allocate("w",dw)
        if curv is not None:opt["connection_curvature"]=allocate("F",dw)
        energy=np.empty_like(levels,dtype=np.float64)
        block=min(settings.chunk,max(1,(48<<20)//(size//nk)))
        for start in range(0,nk,block):
            idx=slice(start,start+block)
            tile=[np.ascontiguousarray(d[idx]) for d in updates]
            for hasher,t in zip(digests,tile):hasher.update(t)
            result=_optical_operator_update(levels[idx],V[idx],W[idx],*tile,
                          k_fractional=node["k_fractional"][idx],
                          connection_curvature=None if curv is None else curv[idx])
            energy[idx],v[idx],w[idx]=result[:3]
            if curv is not None:opt["connection_curvature"][idx]=result[3]
        for hasher in digests:summary.update(hasher.digest())
        if settings.operator_frame=="newton" or "orbital_step" in c:
            bound=getattr(settings,"orbital_defect_ratio",0.)*settings.eta_ev
            details["orbital_step"]=OpticalOrbitalStep._read(node,c,summary.hexdigest(),limit_ev=bound)
        yield energy,v,w
        details.update(correction_sha256=origin,parent_sha256=parent,operator_frame=settings.operator_frame)


def _optical_dc_diagnostic(refinement_info,ops):
    if refinement_info is not None and "unconstrained_dc" in refinement_info:
        dc=refinement_info.pop("unconstrained_dc")
        if ops:
            R=np.asarray(ops)
            dc=np.einsum("mia,mjb,mkc,abc->ijk",R,R,R,dc,optimize=True)/len(R)
        D=dc-(dc+dc.swapaxes(0,1)+dc.swapaxes(0,2))/3.
        refinement_info.update(finite_grid_dc=dc.tolist(),ward_defect=float(np.linalg.norm(D)),
              ward_relative=float(np.linalg.norm(D)/np.linalg.norm(dc)) if np.any(dc) else None)


def _ipa_checked_edges(edge_witness):
    if edge_witness is not None:
        z=np.asarray(edge_witness,dtype=np.float64)
        if (z.shape!=(3,) or not np.isfinite(z).all() or z[2]<0.
                or z[2]+(2.**-23)*np.abs(z).sum()<z[1]-z[0]):
            raise ValueError("Supply consistent valence, conduction and direct edge witnesses")
        edge_witness=z
    return edge_witness
