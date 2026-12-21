

def _band_project(e, c, s, row, xp, *, weights=None, levels_only=False):
    """Positive part of Mulliken populations, summed before clipping and normalized per structure."""
    n = row.nodes.stop - row.nodes.start
    if not row.occupied:
        zero = e[0, 0]*0.
        return zero, zero, zero, zero, zero, _barray(np.zeros(n), e, xp)
    val, cond = e[:, row.occupied-1], e[:, row.occupied]
    vbm, cbm = _bmax(val, 0, xp), _bmin(cond, 0, xp)
    gap = xp.where(cbm > vbm, cbm-vbm, xp.zeros_like(cbm))
    direct = _bmin(cond-val, 0, xp)
    w = None
    if not levels_only:
        w = _band_population_block(e, c, s, row, vbm, cbm, xp, weights=weights)
        w = xp.maximum(w, xp.zeros_like(w))
        total = _bsum(w, 0, xp)
        w = xp.where(total > 1.e-12, w/(total+1.e-30), xp.ones_like(w)/n)
    # A negative indirect gap is a metal even with a nonzero vertical transition.
    # A logistic with algebraic tails keeps the 10 meV decision point
    # and 5 meV local width while retaining sensitivity far from the edge.
    z = 2.*xp.arcsinh((.01 - (cbm-vbm))/.010)
    return gap, direct, vbm, cbm, z, w


def _band_pad_stack(arrays, xp):
    shape = tuple(max(s) for s in zip(*(x.shape for x in arrays)))
    padded = []
    for a in arrays:
        widths = [(0, d-s) for s, d in zip(a.shape, shape)]
        if any(b for _, b in widths):
            a = (torch.nn.functional.pad(a, tuple(itertools.chain.from_iterable(reversed(widths))))
                 if xp is torch else mx.pad(a, widths))
        padded.append(a)
    return _bstack(padded, 0, xp)


class _GuardedEPCFrame(torch.autograd.Function):
    """Accumulate through the eigensolve, then use the FP32 multiplet VJP."""
    @staticmethod
    def forward(ctx, h, s):
        e, c = _band_eigh(h, s, torch)
        pair = (e.float(), c.float())
        ctx.save_for_backward(*pair)
        ctx.orthogonal = s is None
        ctx.spin_metric = s is not None and h.shape[-2] != s.shape[-2]
        return pair

    @staticmethod
    def backward(ctx, de, dc):
        dh, ds = _band_eigh_adjoint(*ctx.saved_tensors, de, dc, torch)
        if ctx.spin_metric:
            ds = _spin_metric_bar(ds)
        return dh.double(), None if ctx.orthogonal else ds.double()


def _epc_bloch_frame(hr, sr, row, points, xp, *, replay=False):
    """Join the Fourier contraction and the existing CPU Hermitian solve.

    Avoid rounding H(k) twice on the way to a small spectral projector.
    When replaying the saved frame, only H and S are needed. The forward
    and replay use identical coefficients. The public arrays stay FP32.
    """
    with MLXEngine._Scope(mx.cpu) if xp is not torch else nullcontext():
        def transform(x):
            return _bloch_blocks(x.double() if xp is torch else x.astype(mx.float64), row, points, xp)
        h = transform(hr)
        s = None if sr is None else transform(sr)
        if xp is torch:
            pair = _GuardedEPCFrame.apply(h, s) if not replay else (None, None)
            return h.float(), None if s is None else s.float(), *pair
        # Spinless real orbitals acquire real cell-gauge phases at
        # time-reversal invariant momenta. Keep the original complex
        # tangent, including rotations in degenerate subspaces.
        if (not replay and s is None and getattr(row, "real_hopping", False)
                and np.all(2.*points == np.rint(2.*points))):
            e, c = _mlx_real_epc_frame(h, mx.zeros((0,)))
            return h.astype(mx.float32), None, e, c
        pair = (_mlx_guarded_epc_frame(h, mx.zeros((0,)) if s is None else s)
                if not replay else (None, None))
        return h.astype(mx.float32), None if s is None else s.astype(mx.float32), *pair


def _band_supervision_only(batch):
    """Internal objective with no complex frame, GWA or electronic vertex consumer."""
    if not getattr(batch, "_band_spectral_labels", False) or getattr(batch, "_band_snapshot", None) is not None:
        return False
    records = _quantum_records(batch)
    if not records or any("eigenvectors" in r.inputs for r in records):
        return False
    return not any(r.epc for r in records) or _epc_requested_outputs(batch) == ("phonon_freq_mev",)


def _score_band_levels(batch, source, optics):
    """Only an internal scalar score can waive the public path population.

    A path-conditioned optical head always consumes its orbital weights.
    External populations and mesh probes are independent of these eigenvectors.
    Spectral-only routing separately excludes coherent EPC and GWA.
    """
    return (getattr(batch, "_validation_band_stats", None) is not None
            and getattr(batch, "_quantum_label_filter", False)
            and (source != "path" or not optics))


def _band_population_trace(c, s, sites):
    """Detached orbital trace for optical attention. No derivative of a degenerate eigenvector."""
    with torch.no_grad():
        k, d = c.shape[:2]
        if s is None:
            w = c.square().sum(-1)
        elif c.device.type in ("cpu", "cuda"):
            a, b = (torch.complex(v[..., 0], v[..., 1]) for v in (s, c))
            w = (_metric_left(a, b)*b.conj()).real
        else:
            w = (c*_bcomplex(_metric_left(_bblock(s, torch), _bblock(c, torch)), torch)).sum(-1)
        return w.reshape(k, sites, -1, d).sum(2)


def _mlx_band_populations(frame, s, sites):
    """Trace both copies of each realified pair, even inside a larger multiplet."""
    k, size = frame.shape[:2]
    with MLXEngine._Scope(mx.cpu):
        u = mx.stop_gradient(frame)
        v = u if s is None else _metric_left(_bblock(mx.stop_gradient(s), mx), u)
        return .5*mx.sum((v*u).reshape(k, 2, sites, -1, size//2, 2), axis=(1, 3, 5))


def _band_partition(h0, he, s0, se, plan, xp):
    """Gather the hopping graph once, then split using views.

    Separate gathers for every structure have a dense scatter adjoint for
    every output, quadratic in batch size. Keep the original edge order
    (including unmatched edges and periodic self images) in the result.
    """
    counts = [len(r.edges) for r in plan]
    ids = np.concatenate([r.edges for r in plan])
    order = None
    if not np.array_equal(ids, np.arange(len(ids))):
        take = _bindex(ids, he, xp)
        he, se = he[take], se[take]
        order = _bindex(ids.argsort(), se, xp)

    def split(x, lengths):
        if len(lengths) == 1 or not x.shape[0]:
            return (x,)*len(lengths)
        if xp is torch:
            return torch.split(x, lengths, dim=0)
        return mx.split(x, np.cumsum(lengths)[:-1].tolist(), axis=0)

    sites = [r.nodes.stop-r.nodes.start for r in plan]
    images = []
    for r, h, s, a, b in zip(plan, split(he, counts), split(se, counts),
                              split(h0, sites), split(s0, sites)):
        if not r.orthogonal:
            s = s * _band_overlap_scale(s, r, xp)
        images.append((h, s, a, b))
    return images, order


# MLX value-only band scoring. For the orbital metric S = L L*, eliminate
# column p of S and update the partial inverse A of L in the same sweep.
# Columns left of p hold A, the remaining lower triangle is the Schur
# complement. S is a spin scalar, even with magnetic exchange.
_MLX_VAL_INVERSE_METRIC = r"""
uint m=threadgroup_position_in_grid.x;
uint t=thread_index_in_threadgroup;
threadgroup float4 w[N];
threadgroup float2 d;
device float4* Y=reinterpret_cast<device float4*>(dst)+m*N*N;

for (uint idx=t;idx<N*N;idx+=256){
    uint r=idx/N,c=idx%N;
    float4 v=val_load(src,m*N*N+idx);
    float4 u=val_load(src,m*N*N+c*N+r);
    Y[idx]=r<c?float4(0.f):.5f*csum2(v,cc2(u));
}
threadgroup_barrier(mem_flags::mem_device);
for(uint k=0;k<N;k++){
    if(t==0){
        float2 root=sqrt2(Y[k*N+k].xy);
        d=root.x>1.e-12f ? div2(float2(1.f,0.f),root) : float2(as_type<float>(0x7fc00000u));
        Y[k*N+k]=float4(d,0,0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    for(uint j=t;j<N;j+=256){
        if(j<k){
            float4 x=cr2(Y[k*N+j],d);
            Y[k*N+j]=x; w[j]=x;
        } else if(j==k)w[j]=float4(d,0,0);
        else w[j]=cr2(Y[j*N+k],d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=k+1+t/32;i<N;i+=8){
        float4 left=w[i];
        for(uint j=t%32;j<=i;j+=32){
            float4 right=(j>k)?cc2(w[j]):w[j];
            float4 v=j==k?float4(0.f):Y[i*N+j];
            Y[i*N+j]=csum2(v,-cprod2(left,right));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
}
"""

# The two rectangular triangular multiplies form A (A H)*. Thread groups
# visit independent spin rows. Hermitisation afterwards removes roundoff.
_MLX_VAL_WHITEN = r"""
uint m=threadgroup_position_in_grid.z/B,s=threadgroup_position_in_grid.z%B;
uint ry=threadgroup_position_in_grid.y*16;
uint cx=threadgroup_position_in_grid.x*16;
uint i=thread_index_in_threadgroup/16,j=thread_index_in_threadgroup%16;
threadgroup float4 u[16][17],v[16][17];
const device float4* A=reinterpret_cast<const device float4*>(left)+m*N*N;
device float4* C=reinterpret_cast<device float4*>(result)+m*D*D;
float4 x=float4(0.f);
for(uint base=0;base<=ry;base+=16) {
    uint a=ry+i,b=base+j;
    u[i][j]=a<N&&b<=a? A[a*N+b]:float4(0.f);
    if(!PASS){
        uint p=(base+i)*B+s,q=cx+j;
        v[i][j]=p<D&&q<D?val_load(right,m*D*D+p*D+q):float4(0.f);
    } else {
        const device float4* H=reinterpret_cast<const device float4*>(right)+m*D*D;
        uint p=(base+j)*B+s,q=cx+i;
        v[j][i]=p<D&&q<D?cc2(H[q*D+p]):float4(0.f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint t=0;t<16;t++)x=csum2(x,cprod2(u[i][t],v[t][j]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if(ry+i<N && cx+j<D)C[((ry+i)*B+s)*D+cx+j]=x;
"""
_MLX_VAL_RESOLVENT = r"""
// Two solves share each tridiagonal factor. The shifted resolvent is
// applied only to trial vectors; all reported roots are unshifted.
uint col=thread_position_in_grid.x;
uint mat=thread_position_in_grid.y;
uint M=uint(roots_shape[1]);
if(col>=M)return;
const device float4* T=reinterpret_cast<const device float4*>(coeff)+mat*N;
device float4* Y=reinterpret_cast<device float4*>(scratch)+mat*N*M+col;
device uint2* Z=reinterpret_cast<device uint2*>(basis)+mat*N*M+col;
float2 ev=reinterpret_cast<const device float2*>(roots)[mat*M+col];
float2 shift=sum2(ev,float2(0x1.p-40f*max(1.f,abs(ev.x)),0.f));
float2 inv=float2(0.f), f=float2(0.f), off=float2(0.f);
uint key=0x9e3779b9u*(col+1u);
#pragma clang loop unroll(disable)
for(uint i=0;i<N;i++){
    uint x=(key+=0x9e3779b9u) ^ (0x7feb352du*(col+1u));
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    x^=x>>16;
    float2 g=mul2(inv,off);
    float2 pivot=sum2(sum2(T[i].xy,-shift),-mul2(off,g));
    if(abs(pivot.x)<1.e-20f)pivot=float2(-1.e-20f,0.f);
    inv=div2(float2(1.f,0.f),pivot);
    f=sum2(float2(float(x>>8)*0x1.p-23f-1.f,0.f),-mul2(g,f));
    Y[i*M]=float4(inv,f);
    off=T[i].zw;
}
float2 next=float2(0.f);
#pragma clang loop unroll(disable)
for(int i=N-1;i>=0;i--){
    float4 y=Y[i*M];
    next=mul2(y.xy,sum2(y.zw,-mul2(T[i].zw,next)));
    Y[i*M]=float4(y.xy,next*0x1.p-32f);
}
f=float2(0.f);
#pragma clang loop unroll(disable)
for(uint i=0;i<N;i++){
    float4 y=Y[i*M];
    float2 g=i>0?mul2(T[i-1].zw,Y[(i-1)*M].xy):float2(0.f);
    f=sum2(y.zw,-mul2(g,f));
    Y[i*M]=float4(y.xy,f);
}
next=float2(0.f);
#pragma clang loop unroll(disable)
for(int i=N-1;i>=0;i--){
    float4 y=Y[i*M];
    next=mul2(y.xy,sum2(y.zw,-mul2(T[i].zw,next)));
    Z[i*M]=words64(next);
}
"""

_MLX_VAL_INPUT = r"""
inline float4 val_load(const device uint* x, uint i){return pac4(x+4*i);}
inline float4 val_load(const device float* x, uint i){return float4(x[2*i],0.f,x[2*i+1],0.f);}
"""

@functools.lru_cache(maxsize=1)
def _mlx_val_kernels():
    def build(name, source, inputs, outputs):
        return mx.fast.metal_kernel(
            name="e3mu_val_"+name, input_names=inputs, output_names=outputs,
            source=source, header=_MLX_DS_HEADER+_MLX_VAL_INPUT, compile_options={"math_mode": "safe"})
    return (build("chol", _MLX_VAL_INVERSE_METRIC, ["src"], ["dst"]),
            build("triangular", _MLX_VAL_WHITEN, ["left", "right"], ["result"]),
            build("inverse", _MLX_VAL_RESOLVENT, ["coeff", "roots"], ["scratch", "basis"]))


def _mlx_val_roots(h, s):
    """Metal reduction of a whole k panel. GPU inputs never require a complex128 dtype."""
    k, d = h.shape[:2]
    reduce_h, _, sturm = _mlx_ds_kernels()
    chol, triangular, _ = _mlx_val_kernels()
    with MLXEngine._Scope(mx.cpu):
        def packed(x):
            return mx.view(mx.contiguous(x), mx.uint32) if x.dtype == mx.float64 else x
        # Orthogonal jobs use the original binary64 input contract.
        right = packed(h.astype(mx.float64)) if s is None else packed(h)
        metric = packed(s) if s is not None else None
    inv = None
    with mx.stream(mx.gpu):
        if metric is not None:
            n = s.shape[-2]
            spins = d//n
            inv, = chol(inputs=[metric], grid=(256*k, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(k, n, n, 4)], output_dtypes=[mx.float32], template=[("N", n)])
            for side in (0, 1):
                right, = triangular(
                    inputs=[inv, right], grid=(16*((d+15)//16), 16*((n+15)//16), k*spins), threadgroup=(16, 16, 1),
                    output_shapes=[(k, d, d, 4)], output_dtypes=[mx.float32],
                    template=[("PASS", side), ("N", n), ("B", spins), ("D", d)])
        reflect, phase, td = reduce_h(
            inputs=[right], grid=(k*256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(k, d, d, 4), (k, d, 4), (k, d, 2, 2)],
            output_dtypes=[mx.float32]*3, template=[("N", d), ("NT", 256), ("PACKED", int(inv is not None))])
        threads = ((d+31)//32)*32
        pair, = sturm(inputs=[td], grid=(k*threads, 1, 1), threadgroup=(threads, 1, 1),
                      output_shapes=[(k, d, 2)], output_dtypes=[mx.float32], template=[("N", d)])
    return reflect, phase, td, pair, inv


def _mlx_val_levels(td, pair, dtype):
    # Every Sturm root is bracketed independently. Recheck ordering,
    # the first two moments and range before making a population window.
    with MLXEngine._Scope(mx.cpu):
        e, t = (x[..., 0].astype(mx.float64)+x[..., 1].astype(mx.float64) for x in (pair, td))
        mx.eval(e, t)
        a, b = np.asarray(e), np.asarray(t)
        if not (np.all(np.isfinite(a)) and np.all(np.abs(b) <= 128.) and
                np.all(np.max(np.abs(b), axis=(1, 2)) >= 2.**-30)):
            return None
        r1, r2 = b[..., 0].sum(1), (b[..., 0]**2+2.*b[..., 1]**2).sum(1)
        if (np.any(np.diff(a, axis=1) < 0.) or
                np.any(np.abs(a.sum(1)-r1) > 1.e-11*a.shape[1]) or
                np.any(np.abs((a*a).sum(1)-r2) > 2.e-11*a.shape[1]*(1.+r2))):
            return None
        return e.astype(dtype), e


def _mlx_val_vectors(td, pair, a, b, lanes, *, refine):
    """A rank-revealing residual check follows, including at repeated roots."""
    k, n, width = len(td), td.shape[1], b-a
    with mx.stream(mx.gpu):
        inverse = _mlx_val_kernels()[-1]
        _, words = inverse(
            inputs=[td, pair[:, a:b]], grid=(((width+31)//32)*32, k, 1), threadgroup=(32, 1, 1),
            output_shapes=[(k, n, width, 4), (k, n, width, 2)],
            output_dtypes=[mx.float32, mx.uint32], template=[("N", n)])
    with MLXEngine._Scope(mx.cpu):
        trial = mx.view(words, mx.float64)[..., 0]
        # Keep ill-conditioned inverse iterations out of LAPACK. The whole
        # affected k point is re-solved below, never included as a zero row.
        valid = mx.all(mx.isfinite(trial), axis=(1, 2))
        trial = mx.where(valid[:, None, None], trial, mx.zeros_like(trial))
        columns = []
        for lane, sl in lanes:
            with mx.stream(_mlx_linalg_lane(lane)) if lane is not None else nullcontext():
                q, _ = mx.linalg.qr(trial[sl], stream=mx.cpu)
                if refine:
                    # Rayleigh--Ritz in the small selected subspace. A near
                    # multiple root can rotate the QR columns substantially
                    # without changing the invariant subspace they span.
                    t = td[sl, ..., 0].astype(mx.float64)+td[sl, ..., 1].astype(mx.float64)
                    tri = t[..., 0, None]*q
                    edge = t[:, :-1, 1, None]
                    tri = tri + mx.pad(edge*q[:, 1:], [(0, 0), (0, 1), (0, 0)])
                    tri = tri + mx.pad(edge*q[:, :-1], [(0, 0), (1, 0), (0, 0)])
                    block = _bt(q, mx) @ tri
                    _, rotate = mx.linalg.eigh(.5*(block+_bt(block, mx)), stream=mx.cpu)
                    q = q @ rotate
                columns.append(q)
        return mx.view(mx.contiguous(mx.concatenate(columns)), mx.uint32), valid


def _mlx_val_density(h, s, factors, levels, roots, sites, a, b, trace):
    """Recover only complete bands touching the requested spectral interval.

    Check the generalized residual against the original Hermitian pair and
    check C* S C, in binary64. The resolvent shift never enters an energy.
    """
    reflect, phase, td, pair, inv = factors
    k, n, width = len(td), td.shape[1], b-a
    lanes = [(lane, slice(None) if sl is Ellipsis else sl) for lane, sl in _mlx_band_parts(h)]
    bits, valid = _mlx_val_vectors(td, pair, a, b, lanes, refine=h.dtype == mx.float64)
    reconstruct = _mlx_ds_kernels()[1]
    with mx.stream(mx.gpu):
        packed, = reconstruct(inputs=[reflect, phase, bits], grid=(((width+3)//4)*128, k, 1),
                              threadgroup=(128, 1, 1), output_shapes=[(k, n, width, 4)],
                              output_dtypes=[mx.uint32], template=[("N", n)])
    with MLXEngine._Scope(mx.cpu):
        c = mx.view(packed, mx.float64)
        stats = []
        for lane, sl in lanes:
            with mx.stream(_mlx_linalg_lane(lane)) if lane is not None else nullcontext():
                def hermitian(x):
                    x = x[sl].astype(mx.float64)
                    r, i = x[..., 0], x[..., 1]
                    return _bblock(mx.stack((.5*(r+_bt(r, mx)), .5*(i-_bt(i, mx))), axis=-1), mx)
                v = mx.concatenate((c[sl, ..., 0], c[sl, ..., 1]), axis=-2)
                if inv is not None:
                    root = inv[sl, ..., ::2].astype(mx.float64)+inv[sl, ..., 1::2].astype(mx.float64)
                    v = _metric_left(_bt(_bblock(root, mx), mx), v)
                    w = _metric_left(hermitian(s), v)
                else:
                    w = v
                res = hermitian(h) @ v - w*roots[sl, None, a:b]
                imag = mx.concatenate((-v[:, n:], v[:, :n]), axis=-2)
                gram = _bt(mx.concatenate((v, imag), axis=2), mx) @ w
                err = mx.max(mx.sum(res*res, axis=1), axis=1)
                orth = mx.max(mx.abs(gram-mx.eye(2*width, width, dtype=mx.float64)), axis=(1, 2))
                density = mx.sum((w*v).reshape(len(v), 2, sites, -1, width), axis=(1, 3))
                stats.append((density.astype(h.dtype), mx.stack((err, orth), axis=1)))
        pop = mx.concatenate([p[0] for p in stats])
        checks = mx.concatenate([p[1] for p in stats])
        mx.eval(pop, checks, valid)
        measures = np.asarray(checks)
        tol = 2.e-11 if h.dtype == mx.float64 else 2.e-8
        retry = ~(np.asarray(valid) & (measures[:, 0] <= tol**2) & (measures[:, 1] <= tol))
        pop = mx.pad(pop, [(0, 0), (0, 0), (a, n-b)])
        if np.any(retry):
            # Subspace iteration can fail for a cluster at the interval
            # boundary. Recompute just those k, with their entire metric
            # and full density. Never replace a band by its neighbour.
            index = mx.array(np.flatnonzero(retry), dtype=mx.int32)
            hh = h[index]
            ss = None if s is None else s[index]
            exact, frame = _mlx_band_trace_frame(hh, ss)
            exact_pop = _mlx_band_populations(frame, ss, sites)
            levels[index] = exact
            pop[index] = exact_pop
            mx.eval(levels, pop)
            if trace is not None:
                trace["refined_k"] = trace.get("refined_k", 0)+len(index)
        return levels, pop


_MLX_VAL_UNAVAILABLE = False


def _val_population_span(levels, occupied, extrema):
    """Provisional range, enlarged on demand. Never infer the global gap from a tile."""
    v = float(levels[:, occupied-1].max())
    c = float(levels[:, occupied].min())
    if extrema is not None:
        v, c = max(extrema[0], v), min(extrema[1], c)
    # Include whole near-degenerate groups around both boundaries. The
    # actual half-eV projector is applied once, by _band_project, at the end.
    lo, hi = min(v, c)-.5, max(v, c)+.5
    pad = 64.*np.finfo(levels.dtype).eps*max(1., abs(lo), abs(hi))
    indices = np.flatnonzero(((levels >= lo-pad) & (levels <= hi+pad)).any(axis=0))
    span = (int(indices[0]), int(indices[-1])+1) if indices.size else (0, 0)
    return span, (v, c)


def _val_population_stable(levels, extrema):
    """The hard half-eV window is discontinuous. Resolve ties with the reference solver."""
    lo, hi = min(extrema)-.5, max(extrema)+.5
    eps = max(1.e-10, 2.*np.finfo(levels.dtype).eps*max(1., abs(lo), abs(hi)))
    return not (np.any(np.abs(levels-lo) <= eps) or np.any(np.abs(levels-hi) <= eps))


def _mlx_val_path(h0, s0, row, *, trace=None, levels_only=False):
    """All k, including repetitions, in input order. Bound work per panel."""
    sites = row.nodes.stop-row.nodes.start
    orbitals = h0.shape[1]
    n = sites*orbitals
    s0 = _spatial_metric(s0, row)
    # Cap both the dense factors and the sparse phase expansion. Smaller
    # unified-memory systems get shorter tiles, never shorter paths.
    memory = _mlx_caps().memory_bytes
    capacity = 1 << (21 if memory and memory <= (8 << 30) else 22)
    limit = min(capacity//(n*n), 8*capacity//(len(row.pairs)*orbitals**2))
    panels = (len(row.k)+max(1, limit)-1)//max(1, limit)
    chunk = (len(row.k)+panels-1)//panels
    values, populations, spans, extrema = [], [], [], None
    for start in range(0, len(row.k), chunk):
        grid = row.k[start:start+chunk]
        phase = _band_phase(grid, row.offset, h0, mx)
        h = _bloch_blocks(h0, row, grid, mx, phase=phase)
        s = None if s0 is None else _bloch_blocks(s0, row, grid, mx, phase=phase)
        factors = _mlx_val_roots(h, s)
        solution = _mlx_val_levels(factors[2], factors[3], h.dtype)
        if solution is None:
            if trace is not None:
                trace["retry"] = "roots"
            return None
        e, roots = solution
        if row.occupied and not levels_only:
            (a, b), extrema = _val_population_span(np.asarray(e), row.occupied, extrema)
            # A very wide window defeats the rectangular solve.
            if b-a > max(n//2, 128):
                if trace is not None:
                    trace["retry"] = "wide"
                return None
            if a < b:
                e, pop = _mlx_val_density(h, s, factors, e, roots, sites, a, b, trace)
            else:
                pop = mx.zeros((len(e), sites, n), dtype=e.dtype)
            spans.append((a, b))
            populations.append(pop)
        values.append(e)
        del factors, h, s
    # A metal's indirect overlap can grow on the very last panel. If it
    # opens up a previously absent band, redo the entire graph through the
    # exact dense route rather than dropping any part of the wavefunction.
    if row.occupied and not levels_only:
        extrema = (max(float(np.asarray(x)[:, row.occupied-1].max()) for x in values),
                   min(float(np.asarray(x)[:, row.occupied].min()) for x in values))
        for e, (a, b) in zip(values, spans):
            levels = np.asarray(e)
            (left, right), _ = _val_population_span(levels, row.occupied, extrema)
            if (left < right and (left < a or right > b)) or not _val_population_stable(levels, extrema):
                if trace is not None:
                    trace["retry"] = "window"
                return None
    if trace is not None:
        trace.update(points=sum(len(e) for e in values), panels=len(values), spans=spans)
    e = mx.concatenate(values)
    w = mx.concatenate(populations) if populations else None
    return e, _band_project(e, None, None, row, mx, weights=w, levels_only=levels_only)


def _val_record_work(totals, trace, points, accepted):
    """Count distinct requested slots including repeated endpoints, never reward retries."""
    repaired = int(trace.get("refined_k", 0))
    native = repaired if accepted else points
    retry = repaired if accepted else points if "retry" in trace else 0
    for key, value in (("total_k", points), ("metal_k", points-native),
                       ("native_k", native), ("retries_k", retry)):
        totals[key] = totals.get(key, 0)+value


def _mlx_validation_spectrum(h, s, row, *, trace=None, levels_only=False):
    """Bounded validation optimization. A retry always scores the entire structure."""
    global _MLX_VAL_UNAVAILABLE
    n = (row.nodes.stop-row.nodes.start)*h.shape[1]
    if (_MLX_VAL_UNAVAILABLE or not 16 <= n <= 384 or len(row.k) < 48 or
            len(row.k)*n**3 < 1600000 or not _mlx_ds_supported() or not hasattr(mx.linalg, "qr")):
        return None
    policy = os.environ.get("E3MU_MLX_VALIDATION_SOLVER", "auto").strip().lower()
    if policy not in ("auto", "native"):
        raise ValueError("E3MU_MLX_VALIDATION_SOLVER must be auto or native")
    if policy == "native" or (h.dtype == mx.float64 and os.environ.get(
            "E3MU_MLX_FP64_SOLVER", "auto").strip().lower() == "cpu"):
        return None
    try:
        return _mlx_val_path(h, s, row, trace=trace, levels_only=levels_only)
    except (RuntimeError, TypeError) as exc:
        _MLX_VAL_UNAVAILABLE = True
        warnings.warn(f"MLX validation accelerator unavailable ({exc}). Retrying the full native path.",
                      RuntimeWarning, stacklevel=2)
        return None


def _mlx_trace_panel(h, metric, sites, key, budget, tape, replay):
    """A tile contains independent eigenproblems, never a padded Hilbert space."""
    if replay and key in tape:
        e, frame = tape[key]
        return _mlx_replay_trace(h, h[:0] if metric is None else metric, e, frame), None
    e, frame = _mlx_orthogonal_trace(h) if metric is None else _mlx_band_trace(h, metric)
    weight = _mlx_band_populations(frame, metric, sites) if sites and not replay else None
    if not replay and tape is not None:
        size = (frame.size + e.size)*(8 if frame.dtype == mx.float64 else 4)
        if size <= budget[0]:
            budget[0] -= size
            tape[key] = mx.stop_gradient(e), mx.stop_gradient(frame)
    return e, weight


def _mlx_band_panels(images, plan, elements):
    """Bucket independent Bloch problems by actual orbital dimension and metric."""
    groups = {}
    for g, row in enumerate(plan):
        n = row.nodes.stop-row.nodes.start
        d = images[g][2].shape[1]
        if (row.solve and not row.teacher_only and _band_support(row) is None and len(row.k)*(n*d)**2 <= elements//2
                and len(row.k)*len(row.pairs)*d*d <= (1 << 23)):
            key = n, d, row.orthogonal, row.spin_scalar_metric
            groups.setdefault(key, []).append(g)
    for (sites, width, _, _), graphs in groups.items():
        limit = elements//(sites*width)**2
        first = 0
        while first < len(graphs):
            stop, count = first, 0
            while stop < len(graphs) and count+len(plan[graphs[stop]].k) <= limit:
                count += len(plan[graphs[stop]].k)
                stop += 1
            ids = tuple(graphs[first:stop])
            first = stop
            if len(ids) < 2:
                continue
            yield ids, sites, sites*width, count


def _mlx_panel_blocks(images, plan, ids):
    blocks, metrics = [], []
    for g in ids:
        row = plan[g]
        h, s, a, b = images[g]
        blocks.append(_bloch_blocks(mx.concatenate([a, h]), row, row.k, mx))
        if not row.orthogonal:
            spatial = _spatial_metric(mx.concatenate([b, s]), row)
            metrics.append(_bloch_blocks(spatial, row, row.k, mx))
    metric = mx.concatenate(metrics) if metrics else None
    return mx.concatenate(blocks), metric


def _mlx_panel_frames(images, plan, spectral):
    """Amortize transfers over short paths. Never merge occupations, k grids or extrema."""
    results = {}
    for ids, _, n, count in _mlx_band_panels(images, plan, 1 << 21):
        if not _mlx_ds_eligible(count, n, True):
            continue
        h, s = _mlx_panel_blocks(images, plan, ids)
        answer = _mlx_ds_solve(h, s, vectors=True)
        if answer is None:
            continue
        e, c = answer
        k = 0
        for g in ids:
            row = plan[g]
            sl = slice(k, k+len(row.k))
            metric = s[sl] if s is not None else None
            if spectral:
                results[g] = e[sl], _band_project(e[sl], c[sl], metric, row, mx)
            else:
                results[g] = h[sl], metric, e[sl], c[sl]
            k += len(row.k)
    return results


def _mlx_merged_spectra(images, plan, budget, tape, replay):
    """Schedule short paths of the same matrix size in one factorization.

    Keep each Fourier sum, occupied manifold, extrema, optical window and
    training denominator local to its own structure. A long path still
    takes the ordinary k-tiled route. Share its tape budget across packets.
    """
    results = {}
    for ids, sites, _, _ in _mlx_band_panels(images, plan, 1 << 20):
        blocks, metric = _mlx_panel_blocks(images, plan, ids)
        e, w = _mlx_trace_panel(blocks, metric, sites, ("frames", ids),
                                budget, tape, replay)
        if replay:
            w = tape["populations", ids]
        else:
            # Outside the pullback, bounded CPU factorization panels can
            # overlap the construction of subsequent Bloch matrices.
            if hasattr(mx, "async_eval") and mx.default_device() == mx.gpu and ("frames", ids) in tape:
                mx.async_eval(e, w)
            else:
                mx.eval(e, w)
            tape["populations", ids] = w
        k = 0
        for g in ids:
            row = plan[g]
            sl = slice(k, k+len(row.k))
            results[g] = e[sl], _band_project(e[sl], None, None, row, mx, weights=w[sl])
            k += len(row.k)
    return results


def _band_spectral_tiles(h_image, s_image, row, xp, *, graph, budget, tape=None, replay=False, tile=None, levels_only=False):
    """Exact full-path eigenvalue and optical population supervision.

    Work in each graph's actual Hilbert space. The spectra and atomic
    Mulliken weights are the only quantities concatenated over k. Take
    all extrema, degeneracy windows and normalizations *after* this join.
    Cache spectral projectors within an explicit batch byte budget. Replay
    surplus tiles from the same local blocks when the tape would overflow.
    """
    sites = row.nodes.stop-row.nodes.start
    d = sites*h_image.shape[1]
    support = _band_support(row)
    if support is not None:
        sites = len(support.ids)  # one population per active orbital before the site trace
    s_image = _spatial_metric(s_image, row)
    if tile is None:
        # Bound dense eigensolver workspace as well as sparse-image scratch.
        tile = max(1, min((1 << 20)//(d*d), (1 << 23)//(len(row.pairs)*h_image.shape[1]**2)))
    itemsize = 8 if h_image.dtype == xp.float64 else 4
    values, populations = [], []
    for start in range(0, len(row.k), tile):
        points = row.k[start:start+tile]
        if levels_only:
            # Resolve every k and every occupied and unoccupied eigenvalue.
            # Retain only the levels after each tile. Share the same phases
            # between H and the nonorthogonal metric.
            phase = _band_phase(points, row.offset, h_image, xp)
            h = _bloch_blocks(h_image, row, points, xp, phase=phase)
            metric = None if s_image is None else _bloch_blocks(s_image, row, points, xp, phase=phase)
            e, weight = _band_values(h, metric, xp, native=True), None
            if xp is not torch and len(row.k) > tile:
                mx.eval(e)
        elif xp is torch:
            size = len(points)*d*d*itemsize*2
            keep = size <= budget[0]
            if keep:
                budget[0] -= size
            def solve(h0, s0, grid=points):
                h = _bloch_blocks(h0, row, grid, torch)
                metric = None if s0 is None else _bloch_blocks(s0, row, grid, torch)
                e, c = _band_eigh(h, metric, torch)
                return e, _band_population_trace(c, metric, sites) if row.occupied else None
            if not keep and torch.is_grad_enabled() and (h_image.requires_grad or
                                                           (s_image is not None and s_image.requires_grad)):
                from torch.utils.checkpoint import checkpoint
                e, weight = checkpoint(solve, h_image, s_image, use_reentrant=False, preserve_rng_state=False)
            else:
                e, weight = solve(h_image, s_image)
        else:
            h = _bloch_blocks(h_image, row, points, xp)
            metric = None if s_image is None else _bloch_blocks(s_image, row, points, xp)
            e, weight = _mlx_trace_panel(h, metric, sites if row.occupied else 0,
                                         (graph, start), budget, tape, replay)
            if not replay and len(row.k) > tile:
                mx.eval(e, *(() if weight is None else (weight,)))
        values.append(e)
        if weight is not None:
            populations.append(support.site_sum(weight,xp) if support is not None else weight)
    e = _bcat(values, 0, xp) if len(values) > 1 else values[0]
    if replay:
        w = tape[graph]
    else:
        w = (_bcat(populations, 0, xp) if len(populations) > 1 else
             populations[0] if populations else None)
        if tape is not None:
            tape[graph] = w
    return e, _band_project(e, None, None, row, xp, weights=w, levels_only=levels_only)


def _band_observables(blocks, plan, xp, *, replay=None, epc_precision=False, spectral=False,
                      trace_tape=None, trace_replay=False, trace_budget=1 << 30, trace_tile=None,
                      frame_inference=False, validation_spectrum=None, levels_only=False):
    h0, he, s0, se = blocks
    budget = trace_tape.setdefault("remaining", [trace_budget]) if trace_tape is not None else [trace_budget]
    if spectral and (replay is not None or epc_precision):
        raise RuntimeError("A coherent vertex needs a full electronic frame")
    if levels_only and (not spectral or trace_tape is not None or trace_replay):
        raise ValueError("A training tape or a public query requires its orbital populations")
    hs, ss, evals, vecs, populations, scalars, active, scaled = [], [], [], [], [], [], [], []
    images, order = _band_partition(h0, he, s0, se, plan, xp)
    merged = (_mlx_merged_spectra(images, plan, budget, trace_tape, trace_replay)
              if spectral and xp is not torch and len(plan) > 1 and trace_tile is None
              and trace_tape is not None else {})
    if frame_inference and len(plan) > 1 and validation_spectrum is None:
        merged = _mlx_panel_frames(images, plan, spectral)
    for g, row in enumerate(plan):
        hr, sr, ha, sa = images[g]
        scaled.append(sr)
        if not row.solve:
            # No O(n_orb^3) eigensolve for background PES/optical samples.
            zero = _barray(0., h0, xp)
            block = zero.reshape(1, 1, 1, 1)*_barray(np.zeros(2), h0, xp)
            hs.append(block)
            ss.append(block)
            vecs.append(block)
            evals.append(zero.reshape(1, 1))
            scalars.append(_barray(np.zeros(5), h0, xp))
            if row.snapshot is not None and row.snapshot.get("population") is not None:
                populations.append(_barray(row.snapshot["population"], h0, xp))
            elif row.snapshot is not None and row.snapshot.get("optical_attention") and row.occupied:
                populations.append(_window_population(_bcat((ha, hr), 0, xp),
                                                     _bcat((sa, sr), 0, xp), row, xp))
            else:
                populations.append(_barray(np.zeros(row.nodes.stop-row.nodes.start), h0, xp))
            active.append(zero)
            continue
        if g not in merged:
            h_image = _bcat((ha, hr), 0, xp)
            s_image = None if row.orthogonal else _bcat((sa, sr), 0, xp)
        if spectral:
            projected = merged.get(g)
            if (validation_spectrum is not None and xp is not torch and projected is None
                    and trace_tape is None and not trace_replay and _band_support(row) is None):
                trace = {}
                projected = _mlx_validation_spectrum(h_image, s_image, row, trace=trace, levels_only=levels_only)
                _val_record_work(validation_spectrum, trace, len(row.k), projected is not None)
            if projected is None and levels_only:
                projected = _band_spectral_tiles(h_image, s_image, row, xp, graph=g, budget=budget,
                                                 tile=trace_tile, levels_only=True)
            elif projected is None and row.teacher_only:
                # Only O(k*n) scalar values survive. Do not retain or
                # regenerate O(k*n²) frames for a stopped-gradient teacher.
                key = ("teacher", g)
                if trace_replay and trace_tape is not None and key in trace_tape:
                    projected = trace_tape[key]
                else:
                    stop = torch.detach if xp is torch else mx.stop_gradient
                    projected = _band_spectral_tiles(
                        stop(h_image), None if s_image is None else stop(s_image),
                        row, xp, graph=g, budget=[0], tile=trace_tile)
                    if trace_tape is not None:
                        trace_tape[key] = projected
            elif projected is None:
                projected = _band_spectral_tiles(
                    h_image, s_image, row, xp, graph=g, budget=budget, tape=trace_tape,
                    replay=trace_replay, tile=trace_tile)
            e, (gap, direct, vbm, cbm, z, population) = projected
            evals.append(e)
            scalars.append(_bstack((gap, direct, vbm, cbm, z), 0, xp))
            populations.append(population)
            active.append(_barray(float(row.occupied > 0), h0, xp))
            continue
        if g in merged:
            h, s, e, c = merged[g]
        elif epc_precision:
            s_image = _spatial_metric(s_image, row)
            h, s, e, c = _epc_bloch_frame(h_image, s_image, row, row.k, xp, replay=replay is not None)
        else:
            s_image = _spatial_metric(s_image, row)
            h = _bloch_blocks(h_image, row, row.k, xp)
            s = None if row.orthogonal else _bloch_blocks(s_image, row, row.k, xp)
            if replay is None:
                e, c = _band_inference_frame(h, s, xp) if frame_inference else _band_eigh(h, s, xp)
        if row.orthogonal:
            s = xp.broadcast_to(_bpair(_barray(np.eye(h.shape[-2]), h, xp), xp), h.shape)
        metric = _public_metric(h, s, xp)
        if replay is not None:
            # The cotangent of C is expressed in the *forward* eigenbasis.
            # Re-diagonalizing after a non-deterministic Metal reduction
            # may select different phases or rotate a degenerate subspace.
            g, k, d = len(evals), len(row.k), h.shape[-2]
            e, c = replay[0][g, :k, :d], replay[1][g, :k, :d, :d]
            if len(replay) > 2 and replay[2]:
                e = _mlx_replay_values(h, metric, e, c)
            else:
                e, c = _mlx_replay_eigh(h, metric, e, c)
        gap, direct, vbm, cbm, z, population = _band_project(e, c, s, row, xp)
        hs.append(h)
        ss.append(metric)
        evals.append(e)
        vecs.append(c)
        scalars.append(_bstack((gap, direct, vbm, cbm, z), 0, xp))
        populations.append(population)
        active.append(_barray(float(row.occupied > 0), h, xp))
    data = _bstack(scalars, 0, xp)
    sr_all = _bcat(scaled, 0, xp)
    result = dict(H_realspace=_bcat((h0, he), 0, xp),
                  S_realspace=_bcat((s0, sr_all if order is None else sr_all[order]), 0, xp),
                  eigenvalues_k=_band_pad_stack(evals, xp),
                  band_gap_ev=data[:, 0], band_direct_gap_ev=data[:, 1], vbm_ev=data[:, 2], cbm_ev=data[:, 3],
                  band_zero_gap_logit=data[:, 4], band_teacher_mask=_bstack(active, 0, xp))
    if not levels_only:
        result["band_edge_projection"] = _bcat(populations, 0, xp)
    if not spectral:
        result.update(H_k=_band_pad_stack(hs, xp), S_k=_band_pad_stack(ss, xp),
                      eigenvectors_k=_band_pad_stack(vecs, xp))
    return result


def _band_path_population(out, xp, *, detach=False):
    """Path samples are differentiable unless explicitly used as a frozen prior."""
    values = out["band_edge_projection"].reshape(-1, 1)
    if detach:
        return values.detach() if xp is torch else xp.stop_gradient(values)
    return values


def _band_teacher(result):
    return {k: result[v].detach() for k, v in (
        ("fundamental_gap_pos_ev", "band_gap_ev"), ("direct_gap_ev", "band_direct_gap_ev"),
        ("zero_gap_logit", "band_zero_gap_logit"), ("mask", "band_teacher_mask"))}


def _frozen_band_teacher(out, batch, cfg):
    """Distil only the independent-particle axis of a frozen quadrature.

    A finite mesh *estimates* the band edge. Never use an optical label,
    quasiparticle shift or exciton binding energy to set this target. Give
    direct supervision on the same Hamiltonian priority. The signed gap
    controls the metal probability even when the positive gap is zero.
    """
    like = out["ipa_guarded_gap_ev"].detach()
    vertical = out["ipa_guarded_direct_ev"].detach().reshape_as(like)
    active = out["ipa_active"].detach().reshape_as(like) > 0.
    positive = like.clamp_min(0.)
    gap_weight, logit_weight, _ = _gap_loss_weights(cfg)
    def observed(key):
        target = getattr(batch, key, None)
        if target is None:
            return torch.zeros_like(active)
        mask = getattr(batch, key+"_mask", None)
        if mask is None:
            mask = getattr(batch, key+"_weight", None)
        ok = torch.isfinite(target).reshape_as(active)
        return ok if mask is None else ok & (mask.reshape_as(active)>0.)
    has_gap = observed("ipa_band_gap")
    has_direct = observed("ipa_direct_gap")
    if not cfg.model.independent_ipa:
        has_gap = has_gap | observed("band_gap")
        has_direct = has_direct | observed("direct_gap")
    return dict(fundamental_gap_pos_ev=positive, direct_gap_ev=vertical,
                zero_gap_logit=2.*torch.asinh((.01-like)/.010), mask=active,
                axis="ipa", upper_bound=torch.zeros_like(active),
                skip_fundamental=has_gap if gap_weight else False,
                skip_direct=has_direct if gap_weight else False,
                skip_metal=has_gap if logit_weight else False)


def _band_training_teacher(out, batch, cfg):
    """A restricted path gives upper bounds for the global energy gaps.

    Never replace an independently supervised BZ extremum by a path
    extremum. The sampled path and reference mesh need not be nested.
    Only read target information here in the training objective, never
    in a forward pass or for explicit external teachers.
    """
    teacher = out.get("band_teacher")
    if (getattr(getattr(cfg, "model", None), "optical_frozen_frame", False)
            and "ipa_guarded_gap_ev" in out):
        return _frozen_band_teacher(out, batch, cfg)
    records = _quantum_records(batch)
    if teacher is None or not records:
        return teacher
    bounds = [getattr(r, "gap_scope", None) in ("path", "subset")
              or "_k_inclusion_weight" in r.inputs for r in records]
    # A reference explicitly integrated over the full zone remains
    # a full-zone observation even when we thin k for the optimizer.
    # Conversely a path stays one-sided at any number of samples.
    full = [getattr(r, "gap_scope", None) in ("full", "bz") for r in records]
    if not any(bounds) and not any(full):
        return teacher
    like = teacher["zero_gap_logit"]
    limited, complete = torch.tensor([bounds, full], device=like.device, dtype=torch.bool).reshape(2, *like.shape)
    result = dict(teacher, upper_bound=limited)
    # Never let a cold, nearly flat trial spectrum masquerade as a
    # measured path edge when k sampling retains the true extrema.
    if _quantum_weight(cfg, "w_band_hamiltonian") > 0.:
        def read(r, name):
            data = r.targets.get(name)
            if data is None or not np.asarray(data[1]).all():
                return math.nan
            return float(np.asarray(data[0]).item())
        examples = [(read(r, "band_gap_ev"), read(r, "band_direct_gap_ev")) for r in records]
        pair = like.new_tensor(examples)
        eg, ed = (v.reshape_as(like) for v in pair.unbind(-1))
        known = (limited | complete) & torch.isfinite(eg) & torch.isfinite(ed) & (eg >= 0.) & (ed >= eg)
        result["upper_bound"] = limited & ~(complete & known)
        for key, observed in zip(BandHamiltonianSocket.distillation_targets,
                                  (eg, ed, 2.*torch.asinh((.01 - eg)/.010))):
            result[key] = torch.where(known, observed, teacher[key])
    pos, zero, _ = _gap_loss_weights(cfg)
    def supervised(name):
        ref = getattr(batch, name, None)
        if ref is None:
            return torch.zeros_like(limited)
        mask = getattr(batch, name+"_mask", None)
        if mask is None:
            mask = getattr(batch, name+"_weight", None)
        finite = torch.isfinite(ref).reshape_as(like)
        return finite if mask is None else finite & (mask.reshape_as(like) > 0.)
    if pos or zero:
        gap = supervised("band_gap")
        covered = limited | complete
        if pos:
            result["skip_fundamental"] = covered & gap
            result["skip_direct"] = covered & supervised("direct_gap")
        if zero:
            result["skip_metal"] = covered & gap
    return result


def _band_clusters(values, eta=1.e-4):
    a = np.asarray(values).reshape(-1)
    if not np.isfinite(a).all() or (np.diff(a) < 0.).any():
        raise ValueError("Reference eigenvalues must be finite and sorted")
    return np.split(np.arange(len(a)), np.flatnonzero(np.diff(a) >= eta)+1)


def block_wavefunction_alignment_loss(h, s, reference_vectors, reference_energy,
                                     eta=1.e-4, delta=1., diagonal=1., off_diagonal=1., fermi=None, xp=torch):
    """Block Frobenius GWALoss for a k point. Only the reference frame enters.

    H, S, C use (...,2) complex pairs. Replacing unresolved splittings by
    their cluster mean makes the residual invariant under arbitrary U(d).
    """
    energies = (reference_energy.detach().cpu().numpy() if torch.is_tensor(reference_energy)
                else np.asarray(reference_energy))
    groups = _band_clusters(energies, eta)
    e = energies.astype(float, copy=True)
    for indices in groups:
        e[indices] = e[indices].mean()
    C = _bblock(reference_vectors, xp)
    hproj, sproj = [_bcomplex(_bt(C, xp) @ _bblock(t, xp) @ C, xp) for t in (h, s)]
    residual = hproj - sproj * _barray(e, h, xp)[None, :, None]
    # Sum rectangular blocks with two scatter passes, not a quadratic
    # number of Python kernels. Normalization differs for diagonal blocks.
    ids = _bindex(np.repeat(np.arange(len(groups)), [len(g) for g in groups]), h, xp)
    accumulated = _bscatter(_bsum(residual**2, -1, xp), ids, len(groups), xp)
    norms2 = _bscatter(accumulated.T, ids, len(groups), xp).T
    d = np.array([len(g) for g in groups])
    normalizer = np.outer(d, d)
    np.fill_diagonal(normalizer, d)
    r2 = norms2 / _barray(normalizer, h, xp)
    loss = xp.where(r2 <= delta**2, .5*r2, delta*(xp.sqrt(r2 + 1.e-30) - .5*delta))
    weights = np.full(normalizer.shape, float(off_diagonal))
    np.fill_diagonal(weights, [diagonal*(2. if fermi is not None and abs(e[g[0]]-fermi) <= 3. else 1.)
                               for g in groups])
    return _bsum(loss * _barray(weights, h, xp), (0, 1), xp)
