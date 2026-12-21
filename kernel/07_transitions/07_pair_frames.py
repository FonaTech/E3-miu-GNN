

@dataclass(frozen=True)
class _PairFrameMap:
    """Small descriptor of one verified dipole measure.

    Cache neither large arrays nor an HDF5 handle. Each immutable frame
    obtains fresh read-only views of the original pole arrays. Multiple
    workers have separate descriptors and never share an HDF5 object.
    """
    filename: str
    stat: tuple
    owner: str
    template: Any
    layout: tuple
    screened_index: Optional[Any]

    @classmethod
    def pack(cls,group,name,stat,item):
        if item.index is None or len(item.energy)<512:
            return None
        fields=["energy","linear"]
        if item.screened is not None:
            fields.extend(("screened/energy","screened/linear"))
        layout=[]
        for key in fields:
            ds=group[key]
            pos=_optical_offset(ds,name,stat,ds.shape)
            if pos is None:
                # Compressed or external payloads use the ordinary
                # byte-budgeted decoder. Never map HDF filters as bytes.
                return None
            layout.append((pos,ds.shape))
        blank=dict(energy=np.empty(0),linear=np.empty((0,6)))
        s=item.screened
        shadow=replace(item,screened=None if s is None else replace(s,**blank),**blank)
        return cls(name,stat,group.name,shadow,tuple(layout),getattr(s,"_index",None))

    def resolve(self, *, worker=None):
        # Process-local lru_cache may still refer to an older inode. Check
        # also at IPC delivery, before even inspecting a mapped array.
        if _ipa_index_file(self.filename)!=self.stat:
            raise ValueError("The electron-hole archive changed between worker and reader")
        base=_pair_source_bytes(os.getpid(),self.filename,self.stat)
        def pair(offset):
            return dict(zip(("energy","linear"),(np.ndarray(shape,dtype="<f8",buffer=base,offset=addr)
                            for addr,shape in self.layout[offset:offset+2])))
        screen=self.template.screened
        if screen is not None:
            screen=replace(screen,**pair(2))
            if self.screened_index is not None:
                object.__setattr__(screen,"_index",self.screened_index)
        record=replace(self.template,screened=screen,**pair(0))
        for obj in (record,screen):
            if obj is not None:
                for a in vars(obj).values():
                    if isinstance(a,np.ndarray):
                        a.setflags(write=False)
        object.__setattr__(record,"_archive_identity",
                           (self.filename,self.owner,self.stat))
        if worker is None:
            worker = torch.utils.data.get_worker_info() is not None
        if worker:
            object.__setattr__(record,"_worker_frame",self)
        return record


def _ipa_archive_frame(group, path, *, pair=None):
    """Read a verified table from an immutable local archive once per process.

    Bounded by decompressed bytes, not by the number of spectra. Cached
    arrays are read-only. A changed inode, digest, write time or file
    size creates a different identity. In-memory files and writable
    archives deliberately take the uncached path.
    """
    stat=_ipa_index_file(path)
    key=(path,group.name,stat,group.attrs.get("sha256"),pair is not None)
    store,lock=_ipa_process_frames(os.getpid())
    with lock:
        cache=store["cache"]
        if key in cache:
            cache.move_to_end(key)
            cached=cache[key][0]
            return cached.resolve() if isinstance(cached,_PairFrameMap) else cached
    if pair is None:
        item=FrozenOpticalTransitions.read(group)
    else:
        item=pair._decode(group)
        if "pair_index" in group:
            item=replace(item,index=_PairCauchyIndex.open(group,stat))
    if _ipa_index_file(path)!=stat:
        raise ValueError("Electronic archive changed during read")
    arrays=[a for obj in (item,getattr(item,"collective",None),getattr(item,"screened",None),getattr(item,"thermal",None)) if obj is not None
            for a in vars(obj).values() if isinstance(a,np.ndarray)]
    cost=sum(a.nbytes for a in arrays)
    for a in arrays:
        a.setflags(write=False)
    # replace() drops this non-init identity. A derived frame can never
    # accidentally fetch the source frame's unmodified quadrature.
    object.__setattr__(item,"_archive_identity",key[:3])
    if pair is None and item.thermal is not None:
        object.__setattr__(item,"_archive_count",len(group.parent))
    cached=_PairFrameMap.pack(group,path,stat,item) if pair is not None else None
    if cached is not None:
        # Charge the in-memory descriptor including residual metadata,
        # not the OS-managed file-backed working set.
        cost=2048+sum(a.nbytes for a in (item.pose,item.edges))
        if _ipa_index_file(path)!=stat:
            raise ValueError("Electron-hole payload changed while checking its layout")
    else:
        cached=item
    # Compressed thermal moments cannot be mapped. Balance their bounded
    # decoder with the analytic disks. Keep independent workers small.
    cap=(64 if torch.utils.data.get_worker_info() is None and
         (getattr(item,"thermal",None) is not None or store.get("thermal")) else 32)<<20
    if cost<=cap//4:
        with lock:
            if key not in cache:
                while cache and (store["bytes"]+cost>cap or len(cache)>=512):
                    store["bytes"]-=cache.popitem(last=False)[1][1]
                cache[key]=(cached,cost)
                store["bytes"]+=cost
    return cached.resolve() if isinstance(cached,_PairFrameMap) else item


@functools.lru_cache(maxsize=1)
def _ipa_process_frames(pid):
    from collections import OrderedDict
    return dict(cache=OrderedDict(),bytes=0,thermal=OrderedDict(),counts=OrderedDict(),
                disk_lock=threading.RLock()),threading.RLock()


def _thermal_replay(row, grid, bounds, tape):
    """An optional RAM index of a verified, repeatedly used frozen vertex.

    The grid supplies a domain bound only. Each evaluation uses its live
    complex argument and exact analytic jet derivative. No fit data or AD
    graph enters the process cache. Single visits use the original moments.
    """
    if bounds is None or "shg" not in bounds[1] or len(grid)<16:return None
    if isinstance(tape,dict) and "disk" in tape:return tape["disk"]
    if isinstance(tape,dict):tape["disk"]=None
    source=_ipa_table_key(row,False)
    if source is None:return None
    eta,axes=bounds
    lo,hi=axes["shg"]
    vertex=row.thermal
    floor=5.*vertex.radius
    if not (0.<=lo<=hi<float("inf") and floor<=eta<float("inf")):return None
    first=1.375*floor
    h=max(floor,math.ldexp(first,math.floor(math.log2(eta/first))))
    n=hi/(_IPA_JET_STEP*h)
    if not (h<=eta<=2.*h and n<=384):return None
    length=max(16,16*math.ceil(n/16))
    key=(source,h,length)
    store,_=_ipa_process_frames(os.getpid())
    # Never block the HDF5 prefetcher on the FFT.
    with store["disk_lock"]:
        hot,counts=store["thermal"],store["counts"]
        age=store["age"]=store.get("age",0)+1
        if key in hot:
            data,_=hot.pop(key)
            hot[key]=(data,age)
        else:
            work=counts.pop(key,0)+len(grid)*len(vertex.energy)
            counts[key]=work
            if len(counts)>2048:counts.popitem(last=False)
            # Admit on repeated expensive visits. Avoid rebuilding on
            # every pass over a corpus larger than the resident budget.
            cap=64<<20
            cost=(length+2)*_IPA_JET_SIZE*18*16
            eager=isinstance(tape,dict) and getattr(row,"_archive_count",cap)*cost<=cap
            if not eager and (work<=len(grid)*len(vertex.energy) or work<49152):return None
            used=store.get("thermal_bytes",0)
            while used+cost>cap:
                if not hot or age-next(iter(hot.values()))[1]<1024:return None
                old=hot.popitem(last=False)[1][0]
                used=store["thermal_bytes"]=used-old.nbytes
            try:
                data=_thermal_m2l(vertex.energy,vertex.moments,vertex.radius,h,length*_IPA_JET_STEP*h)
            except ImportError:
                return None
            hot[key]=(data,age)
            store["thermal_bytes"]=used+data.nbytes
            counts.pop(key,None)
    result=data,h
    if isinstance(tape,dict):tape["disk"]=result
    return result


def _ipa_table_key(row,screened):
    if isinstance(row,_IndexedOpticalFrame):
        key=(row.filename,row.owner,row.stat)
    else:
        key=getattr(row,"_archive_identity",None)
    if key is None:
        return None
    path,name,stat=key
    if _ipa_index_file(path)!=stat:
        raise ValueError("Frozen optical source changed between batches")
    return path,name+("/collective" if screened else ""),stat


@dataclass(frozen=True)
class _IndexedOpticalFrame:
    """File identity and verified offsets only. No open HDF5 handles or AD
    tapes cross minibatch/worker boundaries. A non-indexed request resolves
    the original analytic poles without clipping energy or linewidth.
    """
    filename: str
    owner: str
    stat: tuple
    gap: float
    occupied: int
    spinor: bool
    mesh: Union[int,Tuple[int,int,int]]
    min_eta: float
    source: str
    fingerprint: str
    pose: np.ndarray
    edges: np.ndarray
    plasma: np.ndarray
    lower: tuple
    limit: float
    strips: dict
    collective: Any = None
    shg_quadrature: str = "product"
    thermal: bool = False

    @classmethod
    def open(cls, group):
        if group.file.driver not in ("sec2","stdio") or group.file.mode!="r":
            return FrozenOpticalTransitions.read(group)
        path = os.path.abspath(group.file.filename)
        if "retarded_index" not in group:
            return _ipa_archive_frame(group,path)
        return cls._checked(path, group.name, _ipa_index_file(path))

    @classmethod
    @functools.lru_cache(maxsize=1024)
    def _checked(cls, path, owner, stat):
        with h5py.File(path,"r") as f:
            g=f[owner]
            index=g["retarded_index"]
            seal=index.attrs.get("encoded_sha256")
            if seal and "collective" not in g and seal==_ipa_archive_signature(g):
                a=g.attrs
                table=SimpleNamespace(gap=float(a["gap"]),occupied=int(a["occupied"]),spinor=bool(a["spinor"]),
                    mesh=_ipa_mesh_key(a["mesh"]),min_eta=float(a["min_eta"]),source=str(a["source"]),
                    fingerprint=str(a["fingerprint"]),pose=g["pose"][:],edges=g["edges"][:],
                    plasma=g["plasma"][:],collective=None)
            else:
                table=FrozenOpticalTransitions.read(g)
            lower=tuple(float(v) for v in index.attrs["lower_ev"])
            limit=float(index.attrs["limit_ev"])
            if (index.attrs.get("schema")!=_IPA_GRID_SCHEMA
                    or index.attrs.get("source_sha256")!=g.attrs.get("sha256")
                    or table.edges is None or table.collective is not None
                    or (table.gap<=_IPA_DEG_EV and "thermal_shg" not in g) or not lower or min(lower)<table.min_eta
                    or tuple(sorted(set(lower)))!=lower or index.attrs.get("sha256")!=_ipa_index_signature(index)
                    or not all(math.isfinite(v) for v in lower) or not 0.<limit<float("inf")):
                raise ValueError("Stale or invalid frozen optical index")
            offsets={}
            for j,h in enumerate(lower):
                size=math.ceil(limit/(h*_IPA_JET_STEP))
                for kind,n,d in (("linear",2*size+1,6),("nonlinear",size+1,18)):
                    ds=index[f"{j}/{kind}"]
                    shape=(n,_IPA_JET_SIZE,d,2)
                    ptr = _optical_offset(ds,path,stat,shape)
                    if ptr is None:
                        raise ValueError("Unsupported Cauchy table layout")
                    view=np.memmap(path,mode="r",dtype=np.float64,offset=ptr,shape=shape)
                    if hashlib.sha256(view).hexdigest()!=ds.attrs.get("sha256") or not np.isfinite(view).all():
                        raise ValueError("Invalid Cauchy coefficient checksum")
                    del view
                    offsets[(h,kind)]=(ptr,shape)
            return cls(path,owner,stat,table.gap,table.occupied,table.spinor,table.mesh,table.min_eta,
                       table.source,table.fingerprint,table.pose,table.edges,table.plasma,lower,limit,offsets,
                       shg_quadrature=str(g.attrs.get("shg_quadrature","product")),thermal="thermal_shg" in g)


    def lossless_static(self, xp=torch, *, microscopic=False):
        if self.stat != _ipa_index_file(self.filename):
            raise ValueError("The frozen optical archive changed. Re-open the data view.")
        with h5py.File(self.filename,"r") as f:
            table = FrozenOpticalTransitions.read(f[self.owner])
        return table.lossless_static(xp,microscopic=microscopic)

    def response(self, grids, width, shift, xp=torch, *, observation=None, window=8.,
                 _adjoint=True, local_fields=False, microscopic=False, _strip=None,_bounds=None,_shared=None, observation_delta=None):
        if self.stat != _ipa_index_file(self.filename):
            raise ValueError("The frozen optical archive changed. Re-open the data view.")
        width, shift = width.reshape(()), shift.reshape(())
        if _epc_guard_digits(width, xp):
            with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
                def wide(v):
                    return v.double() if xp is torch else v.astype(mx.float64)
                vals = self.response({k:wide(v) for k,v in grids.items()}, wide(width), wide(shift), xp,
                                     observation_delta=None if observation_delta is None else wide(observation_delta),
                                     observation=observation, window=window, _adjoint=_adjoint,
                                     local_fields=local_fields, microscopic=microscopic, _strip=_strip,_bounds=_bounds,_shared=_shared)
                return ({k:v.float() for k,v in vals.items()} if xp is torch else _mlx_epc_features(vals))
        def original():
            with h5py.File(self.filename,"r") as f:
                table = FrozenOpticalTransitions.read(f[self.owner])
            return table.response(grids,width,shift,xp,observation=observation,window=window,
                                  observation_delta=observation_delta,
                                  _adjoint=_adjoint,local_fields=local_fields,microscopic=microscopic)
        if microscopic or (xp is torch and width.device.type!="cpu"):
            return original()
        def strip(a):
            return next((v for v in self.lower if v<=a<=2.*v),None)
        zero = xp.zeros_like(width)
        gap = _barray(self.gap,width,xp)
        shift = zero if self.thermal else xp.where(gap+shift>_IPA_DEG_EV,shift,zero)
        eta = _ipa_ordinate(width,xp) if _bounds is None else _bounds[0]
        h = strip(eta)
        bse = "bse" in grids
        observed = bse and observation is not None
        offset = shift if observation_delta is None else shift-observation_delta
        screen = local_fields and not self.thermal and "shg" in grids
        if (h is None or (observed and strip(float(observation)) is None)
                or (screen and strip(2.*eta) is None)):
            return original()
        for key,w in grids.items():
            if not len(w):
                return original()
            lo,hi = ((_ipa_ordinate(xp.min(w),xp),_ipa_ordinate(xp.max(w),xp)) if _bounds is None else _bounds[1][key])
            if not (0.<=lo<=hi):
                return original()
            span = 0.
            if key == "bse":
                span = abs(_ipa_ordinate(shift,xp))
                if observed and observation_delta is not None:
                    span = max(span, abs(_ipa_ordinate(offset,xp)))
            extent = (hi+span if key=="bse" else
                      2.*hi if key=="shg" and screen else hi)
            if not extent<=self.limit:
                return original()
        slices={}
        def read(k,level):
            if (k,level) not in slices:
                ptr,shape = self.strips[level,k]
                # Copy-on-write mapping, never write to the archive. Indexing
                # copies only the cells needed by the current observation.
                slices[k,level] = _ipa_mapped_block(self.filename,self.stat,ptr,shape)
            return slices[k,level]
        expand = _bindex(_IPA_EXPAND,width,xp)
        def kg(w,damping=width,offset=zero,level=h,positive=False,tag="linear"):
            u = w if positive else _bcat((w,-w),0,xp)
            value = _ipa_lookup_jets(read("linear",level),level,u-offset,damping,xp,False,
                                     cache=_strip,name=tag,adjoint=_adjoint,
                                     plan=_shared if tag in ("linear","in","out") else None)
            if not positive:
                value = value[:len(w)]+_ipa_conj(value[len(w):],xp)
            return value[:,expand].reshape(len(w),3,3,2)
        edge = _barray(self.edges,width,xp)
        res = dict(plasma=_barray(self.plasma,width,xp),gap_ev=gap,direct_gap_ev=edge[2],
                   mesh_gap_ev=edge[0],mesh_direct_ev=edge[1],shg_valid=zero+1.,
                   bse_shift_ev=shift,shg_shift_ev=zero)
        static = zero.reshape(1)
        if "rpa" in grids:
            full = kg(_bcat((static,grids["rpa"]),0,xp))
            res["rpa"],res["alpha"] = full[1:],full[0,...,0]
        else:
            res["alpha"] = kg(static)[0,...,0]
        if bse:
            w = grids["bse"]
            res["bse"] = kg(w,offset=shift,tag="bse")
            if observed:
                res["bse_observed"] = kg(w,float(observation),offset,strip(float(observation)),True,"observed")
        if local_fields:
            res["lf_eligible"] = zero if self.thermal else res["shg_valid"]
        if "shg" in grids:
            w = grids["shg"]
            if screen:
                res["lf_in"] = kg(w,tag="in")
                res["lf_out"] = kg(2.*w,2.*width,level=strip(2.*eta),tag="out")
            value = _ipa_lookup_jets(read("nonlinear",h),h,w,width,xp,True,
                                     cache=_strip,name="odd",adjoint=_adjoint,plan=_shared)
            res["shg"] = value.reshape(len(w),3,6,2)[:,:,expand].reshape(len(w),3,3,3,2)
        return res


_EH_JET_SCHEMA = "e3mu-pair-cauchy-1"
_SCREENED_JET_SCHEMA = "e3mu-screened-cauchy-1"


def _eh_coefficients(t, r, edge, span):
    f = span/(span+np.maximum(0.,t-edge))[:,None]
    return np.concatenate((r,r*f,r*(f*f)),axis=-1)


def _eh_seal(source, lower, limit, span, jets, *, schema=_EH_JET_SCHEMA):
    h = hashlib.sha256(schema.encode()+source.encode())
    h.update(np.asarray([_IPA_JET_STEP,_IPA_JET_SIZE,limit,span,*lower],dtype="<f8"))
    _hash_optical_arrays(h,jets)
    return h.hexdigest()


def _eh_write_jets(node, table, levels, limit, span):
    """Index three independent Cauchy moments. No model inputs or targets.

    B and C could also be reconstructed from divided differences of A.
    Separate tables avoid cancellation in the second divided difference
    when photon energy approaches the form factor pole just below the gap.
    """
    lower = tuple(sorted(set(map(float,levels))))
    if (not lower or table.gap<=_IPA_DEG_EV or
            not all(math.isfinite(x) and x>0. for x in (limit,span,*lower))):
        raise ValueError("A gapped electron-hole table and positive index parameters are required")
    g = node.create_group("pair_index")
    g.attrs.update(schema=_EH_JET_SCHEMA, limit_ev=limit, span_ev=span, lower_ev=lower)
    c = _eh_coefficients(table.energy,table.linear,table.edges[2],span)
    def build():
        for i,h in enumerate(lower):
            v = _ipa_pole_jets(table.energy,c[None],h,limit)
            g.create_dataset(str(i),data=v)
            yield v
    g.attrs["sha256"] = _eh_seal(table.digest(),lower,limit,span,build())


def _screened_write_jets(node, operator, lower, limit):
    """Just the one two-particle resolvent. Reference the first eigenvalue
    here and restore the live physical / native onset at read time."""
    g=node.create_group("pair_index")
    g.attrs.update(schema=_SCREENED_JET_SCHEMA,limit_ev=limit,span_ev=0.,lower_ev=lower)
    def build():
        positive=operator.energy-operator.energy[0]
        for i,h in enumerate(lower):
            v=_ipa_pole_jets(positive,operator.linear[None],h,limit)
            g.create_dataset(str(i),data=v)
            yield v
    g.attrs["sha256"]=_eh_seal(node.attrs["sha256"],lower,limit,0.,build(),schema=_SCREENED_JET_SCHEMA)


@dataclass(frozen=True)
class _PairCauchyIndex:
    filename: str
    stat: tuple
    span: float
    limit: float
    strips: tuple

    @classmethod
    def open(cls,node,stat,*,screened=False):
        g = node["pair_index"]
        schema = _SCREENED_JET_SCHEMA if screened else _EH_JET_SCHEMA
        a = g.attrs
        span,limit = float(a["span_ev"]),float(a["limit_ev"])
        lower = tuple(map(float,a["lower_ev"]))
        path = os.path.abspath(node.file.filename)
        if (a.get("schema")!=schema or not lower or tuple(sorted(set(lower)))!=lower
                or (span!=0. if screened else not (0.<span<math.inf))
                or not all(math.isfinite(v) and v>0. for v in (limit,*lower))):
            raise ValueError("Invalid electron-hole index parameters")
        offsets = []
        def read():
            for i,h in enumerate(lower):
                ds = g[str(i)]
                shape = (2*math.ceil(limit/(_IPA_JET_STEP*h))+1,_IPA_JET_SIZE,6 if screened else 18,2)
                pos = _optical_offset(ds,path,stat,shape)
                if pos is None:
                    raise ValueError("Unsupported electron-hole index layout")
                offsets.append((h,pos,shape))
                yield np.memmap(path,"<f8",mode="r",offset=pos,shape=shape)
        if a.get("sha256")!=_eh_seal(node.attrs["sha256"],lower,limit,span,read(),schema=schema):
            raise ValueError("Stale electron-hole resolvent")
        return cls(path,stat,span,limit,tuple(offsets))

    def evaluate(self,grid,eta,shift,observation,xp,*,cache=None,adjoint=True,
                 _bounds=None,native_shift=None,_bare=False):
        if (xp is torch and grid.device.type!="cpu") or len(grid)<8:
            return None
        def strip(x):
            return next((q for q in self.strips if q[0]<=x<=2.*q[0]),None)
        bulk = strip(_ipa_ordinate(eta,xp) if _bounds is None else _bounds[0])
        obs = strip(float(observation)) if observation>0. else None
        if bulk is None or (observation>0. and obs is None):
            return None
        observed=shift if native_shift is None else native_shift
        if _bounds is None:
            margin=abs(_ipa_ordinate(shift,xp))
            if native_shift is not None and observation>0.:
                margin=max(margin,abs(_ipa_ordinate(observed,xp)))
            extent=_ipa_ordinate(xp.max(xp.abs(grid)),xp)+margin
        else:
            extent=_bounds[1]
        if extent>self.limit:
            return None
        if _ipa_index_file(self.filename)!=self.stat:
            raise ValueError("Electron-hole archive changed during use")
        x = _bcat((grid,-grid),0,xp)-shift
        def read(spec):
            _,loc,shape = spec
            block = _ipa_mapped_block(self.filename,self.stat,loc,shape)
            return block[:,:,:6] if _bare else block
        if _bare and cache is not None and cache is not False:
            cache = cache.setdefault("bare",{})
        data = read(bulk)
        if obs==bulk:
            x = _bcat((x,grid-observed),0,xp)
            width = _bcat((eta+xp.zeros_like(x[:2*len(grid)]),observation+xp.zeros_like(grid)),0,xp)
            return _ipa_lookup_jets(data,bulk[0],x,width,xp,False,cache=cache,name="pair",adjoint=adjoint)
        y = _ipa_lookup_jets(data,bulk[0],x,eta,xp,False,cache=cache,name="pair",adjoint=adjoint)
        if obs is not None:
            o = _ipa_lookup_jets(read(obs),obs[0],grid-observed,observation,xp,False,
                                 cache=cache,name="readout",adjoint=adjoint)
            y = _bcat((y,o),0,xp)
        return y


def _orbital_rows(C, n, cells):
    """Yield the same orthogonal ket frame used by the transition source."""
    step=max(1,262144//(C.shape[1]*C.shape[2]))
    stop=len(C) if cells is None else len(cells.labels)
    for lo in range(0,stop,step):
        sl=slice(lo,min(stop,lo+step))
        q=C[sl] if cells is None else C[cells.labels[sl]]
        yield sl,q[:,:n],q[:,n:]
    if cells is not None:
        for i,s,u,c,_ in cells.patches:
            for j in range(0,len(u),step):
                sl=slice(j,j+step)
                yield (slice(s.start+j,min(s.start+j+step,s.stop)),
                       u[sl].conj().swapaxes(1,2)@C[i],c[sl].swapaxes(1,2)@C[i])


def _orbital_site_response(C, sites, occupied, t, dipole, cells, alpha, count):
    """Partition a clamped dipole susceptibility without assigning band characters.

    Project d_cv/sqrt(E_c-E_v) on each site, once in the electron and
    once in the hole coordinate, then average the two positive Grams.
    Contraction precedes squaring. In particular a rotation in either
    degenerate eigenspace changes no local observable. Work on bounded
    batches of the same subcell eigenvectors as the optical quadrature.
    """
    sites=np.asarray(sites)
    n=occupied
    if (sites.shape!=(C.shape[2],) or sites.dtype.kind not in "iu" or
            not np.array_equal(np.unique(sites),np.arange(count)) or not np.isfinite(C).all()):
        raise ValueError("Provide an orthonormal orbital frame and the site of every orbital")
    blocks=np.zeros((count,3,3))
    # Including time-reversed partners gives the real symmetric response.
    # Each subcell dipole already carries sqrt(w).
    for sl,V,U in _orbital_rows(C,n,cells):
        B=dipole[sl]/np.sqrt(t[sl])[...,None]
        for coeff,source in ((V.conj(),B),(U,B.swapaxes(1,2))):
            Z=coeff.swapaxes(1,2)@source.reshape(len(B),source.shape[1],-1)
            Z=Z.swapaxes(0,1).reshape(C.shape[-1],-1,3)
            np.add.at(blocks,sites,(Z.conj().swapaxes(-1,-2)@Z).real)
    # Congruence maps the sum to the independent reference, including
    # when it contains additional remote bands. Unresolved polarizations
    # have no site information and are shared equally. If the same bands
    # supply both dyads and alpha this reduces to one common prefactor.
    w,U=np.linalg.eigh(blocks.sum(0))
    live=w>np.finfo(float).eps*32.*w[-1]
    a,Q=np.linalg.eigh(alpha)
    root=(Q*np.sqrt(a.clip(min=0.)))@Q.T
    L=root@U[:,live]
    J=(L/np.sqrt(w[live]))@U[:,live].T
    out=J@blocks@J.T+((root@root-L@L.T)/count)
    return .5*(out+out.swapaxes(-2,-1))
