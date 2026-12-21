

# Independent matrices in a k tile are separate LAPACK problems. Limit
# native parallelism *inside each worker* without changing the user's
# PyTorch runtime, Accelerate/MKL environment or data-loader thread count.
@functools.lru_cache(maxsize=1)
def _cpu_inner_teams():
    try:
        from threadpoolctl import ThreadpoolController
        if torch.backends.mkl.is_available() and os.environ.get("MKL_NUM_THREADS") != "1":
            # MKL can launch a second team independently of OpenMP.
            return None
        omp = ThreadpoolController().select(user_api="openmp")
        if omp.info():
            return omp
    except (ImportError, AttributeError, OSError, RuntimeError):
        pass
    return None


def _cpu_worker_start(teams):
    # PyTorch lazily initializes its OMP task on first use in a new
    # thread. Bind that task only after the initialization has run.
    torch.init_num_threads()
    torch.get_num_threads()
    teams.limit(limits=1)


def _cpu_map_ordered(fn, tasks, lanes):
    if lanes < 2 or len(tasks) < 2 or (teams := _cpu_inner_teams()) is None:
        return list(map(fn, tasks))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(lanes, len(tasks)), initializer=_cpu_worker_start,
                            initargs=(teams,), thread_name_prefix="e3mu-cpu") as pool:
        return list(pool.map(fn, tasks))


def _cpu_matrix_lanes(count, n, budget):
    # Do not spend more on scheduling than on the factorization. The
    # upper bound limits live LAPACK scratch even on very wide hosts.
    return max(1, min(count, budget, 12, count * n**3 // (92**3)))


def _torch_band_solve(h, s, *, vectors):
    """Tile the independent generalized CPU solves, keeping a single external VJP."""
    parallel = (h.device.type == "cpu" and h.ndim == 4 and h.shape[0] > 1 and
                (not torch.is_grad_enabled() or not (h.requires_grad or (s is not None and s.requires_grad))))
    lanes = _cpu_matrix_lanes(h.shape[0], h.shape[-2], torch.get_num_threads()) if parallel else 1

    def factor(a, b):
        matrix, inv = _band_reduced_torch(a, b)
        try:
            if not vectors:
                return torch.linalg.eigvalsh(matrix).to(a.dtype)
            e, u = torch.linalg.eigh(matrix)
        except torch.linalg.LinAlgError:
            e, u = _retry_band_eigh(matrix)
            if not vectors:
                return e.to(a.dtype)
        c = torch.view_as_real(u if inv is None else _metric_left(inv.mH, u))
        return e.to(a.dtype), c.to(a.dtype)

    if lanes < 2 or _cpu_inner_teams() is None:
        return factor(h, s)

    @torch.no_grad()
    def solve(part):
        return factor(h[part], _band_metric_slice(s, part))

    k = h.shape[0]
    parts = [slice(k*i//lanes, k*(i+1)//lanes) for i in range(lanes)]
    result = _cpu_map_ordered(solve, parts, lanes)
    if vectors:
        return tuple(torch.cat(group, 0) for group in zip(*result))
    return torch.cat(result, 0)


class _BandHermitianEigh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, s):
        ctx.identity = s is None
        ctx.spin_metric = s is not None and s.shape[-2] != h.shape[-2]
        e, c = _torch_band_solve(h, s, vectors=True)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(e, c)
        return e, c

    @staticmethod
    def backward(ctx, de, dc):
        e, c = ctx.saved_tensors
        if dc is None:
            dh, ds = _band_spectral_adjoint(e, c, de, ctx.identity, torch)
        else:
            dh, ds = _band_eigh_adjoint(e, c, torch.zeros_like(e) if de is None else de, dc, torch)
        if ctx.spin_metric:
            ds = _spin_metric_bar(ds)
        return dh, None if ctx.identity else ds


def _band_eigh(h, s, xp):
    """Solve H C = S C E. None denotes a known, constant identity metric."""
    if xp is torch:
        if h.device.type == "mps":
            result = _BandHermitianEigh.apply(h.cpu(), None if s is None else s.cpu())
            return tuple(x.to(h.device) for x in result)
        return _BandHermitianEigh.apply(h, s)
    return _mlx_orthogonal_eigh(h) if s is None else _mlx_band_eigh(h, s)


def _mlx_metric_inverse(s):
    sb = _bblock(s.astype(mx.float64), mx)
    if hasattr(mx.linalg, "solve_triangular") and hasattr(mx.linalg, "cholesky"):
        # Interleave Re_i, Im_i before triangular factorization. Each
        # diagonal 2 x 2 pivot is a scalar times I. Hence its triangular
        # factor is exactly the realification of complex Cholesky and
        # commutes with J when transformed back to the original layout.
        n = s.shape[-2]
        def permute(matrix, a, b):
            x = matrix.reshape(*matrix.shape[:-2], a, b, a, b)
            return mx.swapaxes(mx.swapaxes(x, -1, -2), -3, -4).reshape(matrix.shape)
        metric = permute(.5*(sb+_bt(sb, mx)), 2, n)
        root = mx.linalg.cholesky(metric, stream=mx.cpu)
        eye = mx.broadcast_to(mx.eye(2*n, dtype=mx.float64), root.shape)
        inv = permute(mx.linalg.solve_triangular(root, eye, upper=False, stream=mx.cpu), n, 2)
    else:
        vals, vecs = mx.linalg.eigh(.5*(sb+_bt(sb, mx)), stream=mx.cpu)
        inv = (vecs / mx.sqrt(vals)[..., None, :]) @ _bt(vecs, mx)
    return inv


def _band_reduced_mlx(h, s):
    inv = None
    normal = _bblock(h.astype(mx.float64), mx)
    if s is not None:
        inv = _mlx_metric_inverse(s)
        if inv.shape[-1] == normal.shape[-1]:
            normal = inv @ normal @ _bt(inv, mx)
        else:
            normal = _bt(_metric_left(inv, _bt(_metric_left(inv, normal), mx)), mx)
    return .5*(normal+_bt(normal, mx)), inv


# Metal double-single arithmetic is confined to inference. A binary64
# array is always kept on an MLX CPU stream. Only uint32 views of its
# storage cross to the GPU. Fast-math contraction would destroy the low
# word of the error-free transforms, so a build lacking safe mode falls
# back to the ordinary FP64 solver.
_MLX_DS_HEADER = r"""
#pragma METAL fp contract(off)
#pragma clang fp reassociate(off)
inline float2 renorm2(float h,float l) {
    float sum=h+l;
    return float2(sum,l-(sum-h));
}
inline float2 sum2(float2 a,float2 b){
    float s=a.x+b.x;
    float z=s-a.x;
    float r=(a.x-(s-z))+(b.x-z);
    return renorm2(s,r+(a.y+b.y));
}
inline float2 mul2(float2 a,float2 b){
    float s=a.x*b.x;
    float r=fma(a.x,b.x,-s);
    return renorm2(s,fma(a.y,b.x,fma(a.x,b.y,fma(a.y,b.y,r))));
}
inline float2 mul1(float2 a,float b) {
    float s=a.x*b;
    return renorm2(s,fma(a.y,b,fma(a.x,b,-s)));
}
inline float2 div2(float2 a,float2 b){
    float q=a.x/b.x;
    return renorm2(q, sum2(a,-mul1(b,q)).x/b.x);
}
inline float2 sqrt2(float2 a){
    if (a.x<=0.0f) return float2(0.f);
    float q=precise::sqrt(a.x);
    return renorm2(q, (fma(-q,q,a.x)+a.y)*(.5f/q));
}
// Load binary64 from two little-endian words. Round the high part to
// nearest-even. Form the low part from the signed integer remainder.
inline float2 pack2(uint lo, uint hi){
    uint f=(hi>>20)&2047u;
    if(f==0u && ((hi&1048575u)|lo)==0u)return float2(0.f);
    if(f<897u)return float2(0.f);
    if(f>1115u)return float2(as_type<float>(0x7fc00000u),0.f);
    uint m=(((hi&1048575u)|1048576u)<<3) | (lo>>29);
    uint tail=lo&536870911u;
    int up=int((tail>268435456u)||((tail==268435456u)&&((m&1u)!=0)));
    int rem=int(tail)-(up<<29);
    float sign=(hi>>31)!=0u?-1.f:1.f;
    return float2(sign*ldexp(float(m+uint(up)),int(f)-1046),sign*ldexp(float(rem),int(f)-1075));
}
inline float4 cprod2(float4 a,float4 b){
    return float4(sum2(mul2(a.xy,b.xy),-mul2(a.zw,b.zw)),sum2(mul2(a.xy,b.zw),mul2(a.zw,b.xy)));
}
inline float4 csum2(float4 a,float4 b) {return float4(sum2(a.xy,b.xy),sum2(a.zw,b.zw));}
inline float4 cc2(float4 a){return float4(a.xy,-a.zw);}
inline float4 cr2(float4 a,float2 r){return float4(mul2(a.xy,r),mul2(a.zw,r));}
inline float2 abs22(float4 v){ return sum2(mul2(v.xy,v.xy),mul2(v.zw,v.zw)); }
inline float2 vSum(float2 v){
    #pragma unroll
    for(ushort i=16;i;i>>=1) v=sum2(v,simd_shuffle_down(v,i));
    return simd_broadcast_first(v);
}
inline float4 zSum(float4 v){
    #pragma unroll
    for(ushort i=16;i;i>>=1) v=csum2(v,simd_shuffle_down(v,i));
    return simd_broadcast_first(v);
}
inline float2 inner2(float4 a,float4 b){ return sum2(mul2(a.xy,b.xy),mul2(a.zw,b.zw)); }
inline float4 pac4(const device uint* a){return float4(pack2(a[0],a[1]),pack2(a[2],a[3]));}
// Round the non-overlapping pair back to a binary64 bit pattern.
inline uint2 words64(float2 v) {
    v=renorm2(v.x,v.y);
    uint h=as_type<uint>(v.x), l=as_type<uint>(v.y);
    uint m=h&8388607u, e=(h>>23)&255u;
    if(e==0u) return uint2(0u,h&0x80000000u);
    if(e==255u)return uint2(0u,0x7ff80000u);
    bool neg=((h^l)>>31u)!=0;
    uint ex=(l>>23)&255u;
    bool borrow=neg && ex && !m;
    uint a=m<<29;
    uint b=(h&0x80000000u)|((e+896u)<<20)|(m>>3);
    if(ex==0u)return uint2(a,b);
    int j=int(ex)+179-int(e)+int(borrow);
    if(j<126)return uint2(a,b);
    uint tail=uint(rint(as_type<float>((uint(j)<<23)|(l&8388607u))));
    if(neg) return uint2(a-tail,b-uint(a<tail));
    uint low=a+tail;
    return uint2(low,b+uint(low<a));
}
"""

_MLX_DS_TRIDIAGONAL = r"""
// One workgroup per independent Hermitian problem. The strict upper
// triangle holds the reflectors, D tracks the complex phase of the
// real tridiagonal basis. No diagonal jitter at degeneracies.
uint mat=threadgroup_position_in_grid.x;
uint t=thread_index_in_threadgroup, lane=t&31u, sg=t>>5;
constexpr uint G=NT/32;
threadgroup float4 u[N];
threadgroup float4 w[N];
threadgroup float boost;
threadgroup float4 orient;
threadgroup float2 mult;
threadgroup float2 dot;
threadgroup float4 phase;
uint base=mat*N*N;
device float4* H=reinterpret_cast<device float4*>(outputH)+base;
device float4* D=reinterpret_cast<device float4*>(outputD)+mat*N;
device float4* T=reinterpret_cast<device float4*>(outputT)+mat*N;
for(uint i=t;i<N*N;i+=NT){
    // PACKED reads an already whitened double-single Hermitian matrix.
    // The ordinary FP64 route still accepts its original binary64 words.
    if(PACKED){
        const device float4* A=reinterpret_cast<const device float4*>(rawH)+base;
        H[i]=.5f*csum2(A[i],cc2(A[(i%N)*N+i/N]));
    } else H[i]=pac4(reinterpret_cast<const device uint*>(rawH)+4*(base+i));
}
if(!t){phase=float4(1,0,0,0); D[0]=phase;}
threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
for(uint k=0;k<N-1;k++){
    if(!sg){
        float a=0.f;
        for(uint j=k+1+lane;j<N;j+=32) {
            float4 b=H[k*N+j];
            a=max(a,max(abs(b.x),abs(b.z)));
        }
        float bmax=simd_max(a);
        int shift=clamp(127-int(as_type<uint>(bmax)>>23u),-90,90);
        float scale=ldexp(1.f,shift);
        float2 acc=float2(0.f);
        for(uint j=k+1+lane;j<N;j+=32)acc=sum2(acc,abs22(scale*H[k*N+j]));
        float2 n2=vSum(acc);
        if(!lane){
            float2 size=sqrt2(n2),one=float2(1,0);
            float4 x0=cc2(H[k*N+k+1]);
            float max0=max(abs(x0.x),abs(x0.z));
            int off=clamp(127-int(as_type<uint>(max0)>>23u),-90,90);
            float4 pivot=x0*ldexp(1.f,off);
            float2 mod0=sqrt2(abs22(pivot));
            float4 dir=mod0.x>0.f?cr2(pivot,div2(one,mod0)):float4(1,0,0,0);
            dir=csum2(dir,cr2(dir,0.5f*sum2(one,-abs22(dir))));
            float2 v0=mod0*ldexp(1.f,clamp(shift-off,-126,126));
            boost=scale;
            orient=cr2(dir,size);
            float2 unorm=mul2(size,sum2(size,v0));
            float2 b=(size.x>0.f)?div2(one,sqrt2(unorm)):float2(0.f);
            mult=sum2(b,mul2(b,.5f*sum2(one,-mul2(unorm,mul2(b,b)))));
            phase=-cprod2(dir,phase);
            phase=csum2(phase,cr2(phase,.5f*sum2(one,-abs22(phase))));
            D[k+1]=phase;
            T[k]=float4(H[k*N+k].xy, size*ldexp(1.f,-shift));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=k+1+t;j<N;j+=NT){
        float4 xj=boost*cc2(H[k*N+j]);
        if(j==k+1)xj=csum2(xj,orient);
        float4 u0=cr2(xj,mult);
        u[j]=u0;
        H[k*N+j]=u0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=k+1+sg;i<N;i+=G){
        float4 total=float4(0.f);
        for(uint j=k+1+lane;j<N;j+=32)total=csum2(total,cprod2(H[i*N+j],u[j]));
        total=zSum(total);
        if(!lane)w[i]=total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float2 total=float2(0.f);
        for(uint j=k+1+lane;j<N;j+=32)total=sum2(total,inner2(u[j],w[j]));
        total=vSum(total);
        if(!lane)dot=-.5f*total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=k+1+t;j<N;j+=NT) w[j]=csum2(w[j],cr2(u[j],dot));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // H <- (I - u u*) H (I - u u*) with u*u = 2, using two rank-one updates.
    for(uint i=k+1+sg;i<N;i+=G){
        float4 wi=w[i],ui=u[i];
        for(uint j=i+lane;j<N;j+=32){
            float4 a=H[i*N+j];
            float4 x=csum2(a,-csum2(cprod2(wi,cc2(u[j])),cprod2(ui,cc2(w[j]))));
            if(j==i)x.zw=float2(0.f);
            H[i*N+j]=x;
            if(j!=i) H[j*N+i]=cc2(x);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
}
if(!t)T[N-1]=float4(H[N*N-1].xy,0,0);
"""

_MLX_DS_FRAME = r"""
// Replay the complex reflectors in reverse order. Each SIMD group
// carries one column from the real tridiagonal eigenframe.
uint mat=threadgroup_position_in_grid.y;
uint tid=thread_position_in_grid.x;
uint col=tid>>5, lane=tid&31u;
// Width M can be smaller than N for a gauge-invariant spectral sum.
uint M=uint(realV_shape[2])>>1;
if(col>=M)return;
constexpr uint V=(N+31)/32;
const device float4* H=reinterpret_cast<const device float4*>(arrH)+mat*N*N;
const device float4* P=reinterpret_cast<const device float4*>(arrD)+mat*N;
const device uint* Z=realV+mat*2*N*M;
device uint4* output=reinterpret_cast<device uint4*>(res)+mat*N*M;
float4 z[V],u[V];
#pragma unroll
for(uint r=0;r<V;r++){
    uint i=32*r+lane;
    if(i<N){
        uint offset=2*(i*M+col);
        z[r]=cr2(P[i],pack2(Z[offset],Z[offset+1]));
    }else z[r]=float4(0.f);
}
for(int k=N-2;k>=0;--k){
    float4 a=float4(0.f);
    #pragma unroll
    for(uint r=0;r<V;r++){
        uint i=32*r+lane;
        u[r]=(i>uint(k)&&i<N)?H[k*N+i]:float4(0.f);
        a=csum2(a,cprod2(cc2(u[r]),z[r]));
    }
    float4 c=zSum(a);
    #pragma unroll
    for(uint r=0;r<V;r++) z[r]=csum2(z[r],-cprod2(u[r],c));
}
#pragma unroll
for(uint r=0;r<V;r++){
    uint i=32*r+lane;
    if(i<N)output[i*M+col]=uint4(words64(z[r].xy),words64(z[r].zw));
}
"""

_MLX_DS_VALUES = r"""
uint mat=threadgroup_position_in_grid.x;
uint col=thread_index_in_threadgroup;
threadgroup float2 d[N];
threadgroup float2 e2[N];
threadgroup float lower[N];
threadgroup float upper[N];
threadgroup float lo,hi;
const device float4* T=reinterpret_cast<const device float4*>(arrT)+mat*N;
device float2* eig=reinterpret_cast<device float2*>(outE)+mat*N;
if(col<N){
    float4 a=T[col];
    d[col]=a.xy;
    e2[col]=mul2(a.zw,a.zw);
    float delta=abs(a.z)+(col>0?abs(T[col-1].z):0.f);
    lower[col]=a.x-delta;
    upper[col]=a.x+delta;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(col<32){
    float low=lower[0],high=upper[0];
    for(uint j=col;j<N;j+=32){low=min(low,lower[j]); high=max(high,upper[j]);}
    low=simd_min(low);
    high=simd_max(high);
    if(!col){
        float edge=max(abs(low),abs(high))*2.e-6f+1.e-20f;
        lo=low-edge;
        hi=high+edge;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(col<N){
    float2 low=float2(lo,0),high=float2(hi,0);
    // Ordered eigenvalues via Sturm inertia. Check the bracket again
    // on both sides of the root, including repeated and zero roots.
    bool certified=true;
    for(uint it=0;it<52;it++){
        float2 cent=0.5f*sum2(low,high);
        if(it>=50)cent=sum2(cent,float2(it==50?-5.e-12f:5.e-12f,0.f));
        float2 p=sum2(d[0],-cent);
        uint rank=(p.x<=0.f);
        #pragma clang loop unroll(disable)
        for(uint i=1;i<N;i++){
            if(abs(p.x)<1.e-23f)p=float2(-1.e-23f,0.f);
            p=sum2(sum2(d[i],-cent),-div2(e2[i-1],p));
            rank+=uint(p.x<=0.f);
        }
        if(it>=50) {
            certified=certified && isfinite(p.x) && ((rank<=col)==(it==50));
        } else if(rank<=col)low=cent;
        else high=cent;
    }
    float2 root=0.5f*sum2(low,high);
    eig[col]=certified?root:float2(as_type<float>(0x7fc00000u),0.f);
}
"""

_MLX_DS_UNAVAILABLE = False


@functools.lru_cache(maxsize=1)
def _mlx_ds_kernels():
    def build(name, src, inputs, outputs):
        return mx.fast.metal_kernel(name="e3mu_ds_"+name, input_names=inputs, output_names=outputs,
                                    source=src, header=_MLX_DS_HEADER, compile_options={"math_mode": "safe"})
    return (build("reduce", _MLX_DS_TRIDIAGONAL, ["rawH"], ["outputH", "outputD", "outputT"]),
            build("reconstruct", _MLX_DS_FRAME, ["arrH", "arrD", "realV"], ["res"]),
            build("values", _MLX_DS_VALUES, ["arrT"], ["outE"]))


def _mlx_ds_reduce(h, s, lanes):
    """Whiten the independent complex columns in true FP64 before the Metal step."""
    if s is None:
        a, b = h[..., 0], h[..., 1]
        return mx.stack((.5*(a+_bt(a, mx)), .5*(b-_bt(b, mx))), axis=-1), None
    n = h.shape[-2]
    tiles, roots = [], []
    for lane, part in lanes:
        with mx.stream(_mlx_linalg_lane(lane)) if lane is not None else nullcontext():
            inv = _mlx_metric_inverse(_band_metric_slice(s, part))
            z = mx.concatenate([h[part][..., 0], h[part][..., 1]], axis=-2)
            y = _metric_left(inv, z)
            # L^-1 H^* L^-* agrees with L^-1 H L^-* after Hermitian symmetrization.
            adj = mx.concatenate([_bt(y[..., :n, :], mx), -_bt(y[..., n:, :], mx)], axis=-2)
            x = _metric_left(inv, adj)
            a, b = x[..., :n, :], x[..., n:, :]
            tiles.append(mx.stack((.5*(a+_bt(a, mx)), .5*(b-_bt(b, mx))), axis=-1))
            roots.append(inv)
    return mx.concatenate(tiles), roots


def _mlx_ds_real_frame(t, lanes):
    """Use a real n-dimensional tridiagonal basis without the artificial doublet."""
    n = t.shape[1]
    upper = t[:, :, 1, None]*mx.eye(n, k=1, dtype=mx.float64)
    tridiagonal = t[:, :, 0, None]*mx.eye(n, dtype=mx.float64)+upper+_bt(upper, mx)
    results = []
    for lane, part in lanes:
        with mx.stream(_mlx_linalg_lane(lane)) if lane is not None else nullcontext():
            results.append(mx.linalg.eigh(tridiagonal[part], stream=mx.cpu))
    return tuple(mx.concatenate(list(a)) for a in zip(*results))


def _mlx_ds_verified_frame(x, c, roots, lanes):
    """Rayleigh quotients, per-column 2-norm residuals and full complex Gram test."""
    n = x.shape[-2]
    panels = []
    for i, (lane, part) in enumerate(lanes):
        with mx.stream(_mlx_linalg_lane(lane)) if lane is not None else nullcontext():
            a, b = c[part][..., 0], c[part][..., 1]
            z = mx.concatenate([a, b], axis=-2)
            hz = _bblock(x[part], mx) @ z
            e = mx.sum(z*hz, axis=-2)/mx.sum(z*z, axis=-2)
            r = hz-z*e[..., None, :]
            residual = mx.max(mx.sum(r*r, axis=-2))
            gram = _bt(mx.concatenate([z, mx.concatenate([-b, a], axis=-2)], axis=-1), mx) @ z
            orth = mx.max(mx.abs(gram-mx.eye(2*n, n, dtype=mx.float64)))
            if roots is None:
                u = c[part]
            else:
                v = _metric_left(_bt(roots[i], mx), z)
                u = mx.stack([v[..., :n, :], v[..., n:, :]], axis=-1)
            panels.append((e, u, residual, orth))
    e, frame = (mx.concatenate([p[j] for p in panels]) for j in (0, 1))
    errors = mx.stack([mx.stack([p[2], p[3]]) for p in panels])
    mx.eval(e, frame, errors)
    err = np.asarray(errors)
    if not (np.all(err[:, 0] <= (2.e-11)**2) and np.all(err[:, 1] <= 2.e-11)):
        return None
    if np.any(np.diff(np.asarray(e), axis=-1) < 0.):
        order = mx.argsort(e, axis=-1)
        e = mx.take_along_axis(e, order, axis=-1)
        frame = mx.take_along_axis(frame, order[:, None, :, None], axis=-2)
    return e, frame


def _mlx_ds_tile(h, s, vectors):
    k, n = h.shape[:2]
    lanes = _mlx_band_parts(h)
    x, roots = _mlx_ds_reduce(h, s, lanes)
    reduce_h, reconstruct, sturm = _mlx_ds_kernels()
    words = mx.view(mx.contiguous(x), mx.uint32)
    with mx.stream(mx.gpu):
        reflect, phase, td = reduce_h(inputs=[words], grid=(k*256, 1, 1), threadgroup=(256, 1, 1),
                                      output_shapes=[(k, n, n, 4), (k, n, 4), (k, n, 2, 2)],
                                      output_dtypes=[mx.float32]*3, template=[("N", n), ("NT", 256), ("PACKED", 0)])
        if not vectors:
            threads = ((n+31)//32)*32
            pair, = sturm(inputs=[td], grid=(k*threads, 1, 1), threadgroup=(threads, 1, 1),
                           output_shapes=[(k, n, 2)], output_dtypes=[mx.float32], template=[("N", n)])
    t = td[..., 0].astype(mx.float64)+td[..., 1].astype(mx.float64)
    # Reject overflow or an unsuitable dynamic range before any LAPACK call.
    # Orthogonal and non-orthogonal Hamiltonians share these checks.
    if not vectors:
        e = pair[..., 0].astype(mx.float64)+pair[..., 1].astype(mx.float64)
        mx.eval(e, t)
    values = np.asarray(t)
    norms = np.max(np.abs(values), axis=(1, 2))
    if not np.all((norms >= 2.**-30) & (norms <= 128.)):
        return None
    if not vectors:
        levels = np.asarray(e)
        if not np.isfinite(levels).all() or np.any(np.diff(levels, axis=-1) < -1.e-11):
            return None
        # Check trace and squared Frobenius norm after bisection.
        trace = values[..., 0].sum(axis=1)
        norm2 = (values[..., 0]**2+2*values[..., 1]**2).sum(axis=1)
        if (np.any(np.abs(levels.sum(1)-trace) > 1.e-11*n) or
                np.any(np.abs((levels**2).sum(1)-norm2) > 2.e-11*n*(1.+norms))):
            return None
        return mx.sort(e, axis=-1) if np.any(np.diff(levels, axis=-1) < 0.) else e
    _, basis = _mlx_ds_real_frame(t, lanes)
    bits = mx.view(mx.contiguous(basis), mx.uint32)
    with mx.stream(mx.gpu):
        packed, = reconstruct(inputs=[reflect, phase, bits], grid=(((n+3)//4)*128, k, 1),
                              threadgroup=(128, 1, 1), output_shapes=[(k, n, n, 4)],
                              output_dtypes=[mx.uint32], template=[("N", n)])
    return _mlx_ds_verified_frame(x, mx.view(packed, mx.float64), roots, lanes)


def _mlx_ds_supported():
    return (not _MLX_DS_UNAVAILABLE and not _MLX_KERNEL_DISABLED
            and os.environ.get("E3MU_MLX_DEVICE", "").strip().lower() != "cpu"
            and _mlx_caps().has_metal_kernel and hasattr(mx, "view") and hasattr(mx, "contiguous")
            and sys.byteorder == "little")


def _mlx_ds_eligible(k, n, vectors, policy=None):
    if not k or not 2 <= n <= 320:
        return False
    if policy is None:
        policy = os.environ.get("E3MU_MLX_FP64_SOLVER", "auto").strip().lower()
    if policy not in ("cpu", "auto", "metal-ds"):
        raise ValueError("E3MU_MLX_FP64_SOLVER must be auto, cpu or metal-ds")
    if policy == "cpu" or not _mlx_ds_supported():
        return False
    if policy == "auto" and (n < 96 or k < 32 or k*n**3 < (100_000_000 if vectors else 65_000_000)):
        return False
    return True


def _mlx_ds_solve(h, s, *, vectors, policy=None):
    """Inference only. Return None whenever true binary64 should handle this tile.

    E3MU_MLX_FP64_SOLVER=cpu disables all mixed solves. metal-ds requests
    the guarded algorithm even on short paths. auto amortizes GPU work
    over the independent k points. No policy overrides the FP64 VJP,
    phonon, coherent EPC or exact differentiation paths.
    """
    global _MLX_DS_UNAVAILABLE
    if h.ndim != 4 or h.dtype != mx.float64:
        return None
    k, n = h.shape[:2]
    if not _mlx_ds_eligible(k, n, vectors, policy):
        return None
    try:
        with MLXEngine._Scope(mx.cpu):
            tile = max(1, (1 << 21)//(n*n))
            panels = []
            for i in range(0, k, tile):
                sl = slice(i, i+tile)
                part = _mlx_ds_tile(h[sl], _band_metric_slice(s, sl), vectors)
                if part is None:
                    return None
                mx.eval(part)
                panels.append(part)
            if len(panels) == 1:
                return panels[0]
            if not vectors:
                return mx.concatenate(panels)
            return tuple(mx.concatenate(list(p)) for p in zip(*panels))
    except (TypeError, RuntimeError) as exc:
        # MLX builds without a strict Metal math mode cannot retain the
        # FMA residual. Retry on the ordinary solver and report it once.
        _MLX_DS_UNAVAILABLE = True
        warnings.warn(f"Metal double-single solver unavailable ({exc}). Using native MLX FP64.",
                      RuntimeWarning, stacklevel=2)
        return None


def _band_inference_frame(h, s, xp):
    if xp is not torch:
        pair = _mlx_ds_solve(h, s, vectors=True)
        if pair is not None:
            return pair
    return _band_eigh(h, s, xp)


def _band_values(h, s, xp, *, native=False):
    """Eigenvalues only for inference. Avoid recovering a complex frame at every k."""
    if xp is torch:
        if h.device.type == "mps":
            return _band_values(h.cpu(), None if s is None else s.cpu(), xp).to(h.device)
        return _torch_band_solve(h, s, vectors=False)
    accelerated = None if native else _mlx_ds_solve(h, s, vectors=False)
    if accelerated is not None:
        return accelerated
    with MLXEngine._Scope(mx.cpu):
        pieces = []
        for lane, part in _mlx_band_parts(h):
            with mx.stream(_mlx_linalg_lane(lane)) if lane is not None else nullcontext():
                normal, _ = _band_reduced_mlx(h[part], _band_metric_slice(s, part))
                vals = (mx.linalg.eigvalsh(normal, stream=mx.cpu) if hasattr(mx.linalg, "eigvalsh")
                        else mx.linalg.eigh(normal, stream=mx.cpu)[0])
                pieces.append((.5*(vals[..., ::2]+vals[..., 1::2])).astype(h.dtype))
        return pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=0)


def _mlx_cpu_lanes():
    # The training thread policy bounds helper work, including Metal's
    # double-precision CPU factorizations. No Python worker pool or BLAS
    # setting is changed here. Older runtimes keep the ordinary serial path.
    if not hasattr(mx, "new_thread_local_stream"):
        return 1
    return min(12, torch.get_num_threads())


@functools.lru_cache(maxsize=12)
def _mlx_linalg_lane(index):
    # Unlike a process-global Stream this can be used by a GUI worker.
    return mx.new_thread_local_stream(mx.cpu)


def _mlx_band_parts(h):
    # Split only inside a bounded tile. A tiny path is faster on one
    # stream. Different k are independent until the global band extrema.
    count = h.shape[0] if h.ndim == 4 else 1
    lanes = _cpu_matrix_lanes(count, h.shape[-2], _mlx_cpu_lanes())
    if lanes < 2:
        return [(None, Ellipsis)]
    return [(i, slice(count*i//lanes, count*(i+1)//lanes))
            for i in range(lanes)]


def _band_metric_slice(s, part):
    return s if s is None or s.ndim != 4 or s.shape[0] == 1 else s[part]


def _mlx_band_eigh_forward(h, s):
    # Bound the lifetime of the 2n x 2n real work arrays independently
    # of path length. The public complex output still spans the entire grid.
    if h.ndim == 4:
        tile = max(1, (1 << 19)//(h.shape[-2]**2))
        if h.shape[0] > tile:
            with MLXEngine._Scope(mx.cpu):
                pieces = []
                for i in range(0, h.shape[0], tile):
                    e, c = _mlx_band_eigh_tile(h[i:i+tile], _band_metric_slice(s, slice(i, i+tile)))
                    mx.eval(e, c)
                    pieces.append((e, c))
                return tuple(mx.concatenate(list(block), axis=0) for block in zip(*pieces))
    return _mlx_band_eigh_tile(h, s)


def _mlx_band_eigh_tile(h, s):
    """Schedule independent real eigensolves before any host frame decisions."""
    with MLXEngine._Scope(mx.cpu):
        factors, output = [], []
        for lane, part in _mlx_band_parts(h):
            with mx.stream(_mlx_linalg_lane(lane)) if lane is not None else nullcontext():
                normal, inv = _band_reduced_mlx(h[part], _band_metric_slice(s, part))
                e, u = mx.linalg.eigh(normal, stream=mx.cpu)
                factors.append((e, u, inv))
        if len(factors) > 1:
            # One barrier per tile, never one per band or individual k.
            mx.eval([a[0] for a in factors])
        for i, (e, u, inv) in enumerate(factors):
            with mx.stream(_mlx_linalg_lane(i)) if len(factors) > 1 else nullcontext():
                e, u = _band_frame(e, u, mx)
                c = u if inv is None else _metric_left(_bt(inv, mx), u)
                n = e.shape[-1]
                c = mx.stack((c[..., :n, :], c[..., n:, :]), axis=-1)
                output.append((e.astype(h.dtype), c.astype(h.dtype)))
        if len(output) == 1:
            return output[0]
        return tuple(mx.concatenate(list(slab), axis=0) for slab in zip(*output))


def _band_population_block(e, c, s, row, vbm, cbm, xp, *, weights=None, start=0):
    """One Mulliken contraction for the full path, panels and window solver.

    The interval between the extrema has the opposite orientation for
    overlapping bands. Keep both pockets instead of making an empty
    projector for large indirect overlaps. Never duplicate a spin scalar S.
    """
    low, high = xp.minimum(vbm, cbm)-.5, xp.maximum(vbm, cbm)+.5
    softness = getattr(row,"population_softness",0.)
    if softness > 0.:
        # Smooth Fermi window in energy, shared across a degenerate space.
        window = .25*(1.+xp.tanh((e-low)/(2.*softness)))*(1.+xp.tanh((high-e)/(2.*softness)))
    else:
        window = (e >= low) & (e <= high)
    if weights is not None:
        probability = weights
    elif row.orthogonal:
        probability = _bsum(c*c, -1, xp)
    else:
        frame = _bcat((c[..., 0], c[..., 1]), -2, xp)
        sc = _metric_left(_bblock(s, xp), frame)
        d = c.shape[-2]
        probability = c[..., 0]*sc[..., :d, :]+c[..., 1]*sc[..., d:, :]
    if getattr(row, "population_weights", None) is not None:
        wk = _barray(row.population_weights[start:start+len(e)], e, xp)
        window = window*wk[:, None]
    n = row.nodes.stop-row.nodes.start
    if weights is None and _band_support(row) is not None:
        return _bsum(row.orbitals.site_sum(_bsum(probability*window[:,None,:],-1,xp),xp),0,xp)
    return _bsum((probability*window[:, None, :]).reshape(len(e), n, -1), (0, 2), xp)
