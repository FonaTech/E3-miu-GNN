

def _retarded_threshold(w, eta, lo, hi, xp):
    """Average sqrt(z^2-t) over t in [lo, hi], Im z>0, Im sqrt>0.

    For endpoint roots a,b use (a^3-b^3)/(a^2-b^2)=a+b-ab/(a+b).
    Recover the smaller quadrature of each root using the product identity.
    No complex dtype, frequency padding, or subtractive cancellation far
    from the onset. The same branch also works at negative frequencies.
    """
    real = w*w-eta*eta
    half = w*eta
    def root(t):
        u = real-t[:,None]
        # Select the same analytic side for the magnitude and the
        # quadratures at u = 0. The signed product keeps d Re/dw at DC.
        above = u >= 0.
        r = xp.sqrt(.5*(xp.sqrt(u*u+4.*half*half)+xp.where(above, u, -u)))
        s = half/r
        return xp.where(above, xp.where(w < 0., -r, r), s), xp.where(above, xp.where(w < 0., -s, s), r)
    a,b = root(lo)
    c,d = root(hi)
    x,y = a+c,b+d
    m,n = a*c-b*d,a*d+b*c
    inv = 1./(x*x+y*y)
    return (2./3.)*(x-(m*x+n*y)*inv),(2./3.)*(y-(n*x-m*y)*inv)


def _causal_interband_kernel(centers, widths, dc, grid, edge, metal, xp, *, sensor=None):
    """Retarded Lorentz oscillator coupled to a continuum with a smooth threshold.

    Average sqrt(z²-t) on the retarded branch over squared onset energies t.
    Above threshold its real part opens absorption. Below threshold its imaginary
    part shifts the dispersion. The metallic fraction mixes in ordinary Ohmic
    damping. The real numerator fixes the intrinsic interband DC weight on every grid.
    """
    lower, upper, span, p, base, damping, numerator = _interband_coefficients(
        centers, widths, dc, edge, metal, xp)
    w = grid.reshape(1, -1)
    if sensor is None:
        velocity = _averaged_sqrt_edge(w ** 2 - lower[:, None], span, xp)
        velocity = xp.where(w < 0., -velocity, velocity)
        shift = _averaged_sqrt_edge(upper[:, None] - w ** 2, span, xp)
        real = (base[:, None] - (w[:, :, None] / centers[:, None]) ** 2
                + damping[:, None] * ((1. - p) * shift)[:, :, None])
        imag = damping[:, None] * (p * w + (1. - p) * velocity)[:, :, None]
    else:
        eta = sensor.reshape(-1,1)
        velocity,shift = _retarded_threshold(w,eta,lower,upper,xp)
        inv = (1./(centers*centers))[:,None,:]
        real = (base[:,None] - (w*w-eta*eta)[:,:,None]*inv
                + damping[:,None]*(p*eta+(1.-p)*shift)[:,:,None])
        imag = (2.*w*eta)[:,:,None]*inv + damping[:,None]*(p*w+(1.-p)*velocity)[:,:,None]
    factor = numerator[:, None] / (real * real + imag * imag)
    return factor * real, factor * imag


def _linear_eta(value):
    return _retarded_eta(value,"Linear")


def _shg_pump_eta(value):
    return _retarded_eta(value,"SHG pump")


def _retarded_eta(value, name):
    """Instrument width in photon eV. Validate at the precision of the stored scalar."""
    eta = float(value)
    if isinstance(value, np.float32) and eta == float(np.float32(1.e-5)):
        return 1.e-5
    if not math.isfinite(eta) or (eta != 0. and eta < 1.e-5):
        raise ValueError(f"{name} width must be 0 or at least 1e-5 eV")
    return eta


def _observation_gain(value):
    gain = float(value)
    if not (math.isfinite(gain) and gain > 0.):
        raise ValueError("An observation gain must be finite and strictly positive")
    return gain


@dataclass(frozen=True)
class _SHGSampling:
    """Observation of an insulating finite length-gauge sum. No trainable gain.

    The material retains the lossless permutation constraint. A source which
    explicitly reports the unprojected sum has a fixed sampling offset D Q(z).
    D is the omitted static mixed-symmetry part per periodic measure. Q(0)=1,
    Q(z)=O(z^-4). All quantities come from the *same* electronic calculation.
    The width here belongs to the reference, independent of the fitted lifetime.
    """
    frame: Any
    eta: float
    defect: np.ndarray
    trace0: float
    axis: np.ndarray
    factor: np.ndarray

    @property
    def pose(self):
        return self.frame.pose

    def _factor(self,w):
        # [4 tr alpha(2z) - tr alpha(z)] / [3 tr alpha(0)] with lossless
        # normalization. The output-leg linewidth must be doubled as well.
        def trace(a):
            width=torch.tensor(a*self.eta,dtype=torch.float64)
            col=self.frame.response({"rpa":torch.as_tensor(a*w,dtype=torch.float64)},
                     width,width*0.,torch,_adjoint=False)["rpa"]
            return col.diagonal(dim1=1,dim2=2).sum(-1).numpy()
        if self.trace0==0.:return np.zeros((len(w),2))
        return (4.*trace(2.)-trace(1.))/(3.*self.trace0)

    def resolve(self,x):
        if not np.isfinite(x).all() or np.min(x)<0.:
            raise ValueError("Invalid photon grid for a sampled SHG observable")
        if x.shape==self.axis.shape and np.array_equal(x,self.axis.astype(x.dtype)):
            return self.factor
        return self._factor(np.asarray(x,np.float64))

    def digest(self,parent):
        h=hashlib.sha256(("e3mu-sampled-lg-v1:"+parent).encode())
        _hash_optical_arrays(h,(np.array([self.eta,self.trace0]),self.defect,self.axis,self.factor))
        return h.hexdigest()

    @classmethod
    def write(cls,parent,frame,eta,dc,axis):
        a=frame.pose[-3:]
        basis=a[a[:,0]!=0.,1:]
        if (not len(basis) or frame.shg_quadrature!="ward" or frame.thermal is not None
                or frame.gap<=_IPA_DEG_EV):
            raise ValueError("Finite LG labels require an insulating periodic Ward frame")
        d=dc-(dc+dc.swapaxes(0,1)+dc.swapaxes(0,2))/3.
        mass=float(2.*np.sum(frame.linear[:,[0,3,5]]/frame.energy[:,None]))
        item=cls(frame,eta,d/np.sqrt(np.linalg.det(basis@basis.T)),mass,axis,np.empty((0,2)))
        if len(axis):item=replace(item,factor=item._factor(axis))
        q=parent.create_group("sampled_shg")
        for k in ("defect","axis","factor"):q.create_dataset(k,data=getattr(item,k))
        q.attrs.update(eta_ev=eta,trace0=mass,sha256=item.digest(parent.attrs["sha256"]))

    @classmethod
    def read(cls,node,frame):
        q=node["sampled_shg"]
        x=cls(frame,float(q.attrs["eta_ev"]),q["defect"][:],float(q.attrs["trace0"]),q["axis"][:],q["factor"][:])
        if (x.axis.ndim!=1 or x.factor.shape!=(len(x.axis),2) or x.defect.shape!=(3,3,3)
             or not 0.<x.eta<float("inf") or not 0.<=x.trace0<float("inf")
             or frame.shg_quadrature!="ward" or frame.thermal or frame.gap<=_IPA_DEG_EV
             or not all(np.isfinite(v).all() for v in (x.axis,x.defect,x.factor))
             or x.digest(node.attrs["sha256"])!=q.attrs.get("sha256")):
            raise ValueError("Invalid or stale finite-grid SHG observation")
        return x


def _sampled_shg_spectrum(spectrum,batch,grid):
    adapters=_fixed_optical_records(batch,"shg_sampling")
    if not adapters:return spectrum
    if grid is None:grid=getattr(batch,"shg_energy",None)
    if grid is None:raise ValueError("Supply the photon grid for finite-mesh SHG")
    w=_mlx_numpy_of(grid).reshape(-1,spectrum.shape[1])
    if len(w) not in (1,len(spectrum)):raise ValueError("Missing observation grids")
    # Prepare two small arrays per row on the host, then perform one
    # separable contraction per batch. No optical labels in this operation.
    a=np.zeros((len(spectrum),spectrum.shape[1],2))
    d=np.zeros((len(spectrum),3,3,3))
    for i,q in adapters:
        a[i]=q.resolve(w[0 if len(w)==1 else i])
        d[i]=q.defect
    return spectrum+spectrum.new_tensor(a)[:,:,None,None,None,:]*spectrum.new_tensor(d)[:,None,:,:,:,None]


def shg_observation(spectrum, batch, *, grid=None):
    """Data-space readout, never a change to the material susceptibility.

    The recorded value is a * (chi^(2) + declared offset) with a positive real gain
    declared by the source. The default is one. Supply a measured gain or
    an explicitly documented TRAIN-only calibration. The independent-
    particle teacher, pretraining, physical predictions and derivatives
    use the original material units, even for mixed-source batches.
    """
    gain = getattr(batch, "shg_observation_gain", None)
    if spectrum is None:return spectrum
    spectrum=_sampled_shg_spectrum(spectrum,batch,grid)
    if gain is None:return spectrum
    gain = torch.as_tensor(gain, dtype=spectrum.dtype, device=spectrum.device).detach()
    return spectrum*gain.reshape(-1, *((1,)*(spectrum.ndim-1)))


_BSE_REFERENCES = ("kernel", "direct", "ipa")


def _bse_reference(ref):
    key = "kernel" if ref is None or ref == "" else str(ref).strip().lower()
    if key not in _BSE_REFERENCES:
        raise ValueError("BSE resonant reference must be kernel, direct or ipa")
    return key


def _bse_frames(batch):
    ref = getattr(batch, "bse_resonant_reference", None)
    if ref is None:
        return None
    refs = (ref,) if isinstance(ref, str) else ref
    codes = tuple(_BSE_REFERENCES.index(_bse_reference(s)) for s in refs)
    return codes if any(codes) else None


def _bse_resonant_grid(grid, frames, qp, direct, ipa, xp):
    """A rigid scissors shift acts on the resolvent argument, not its residues.

    For E_phys = E_native + D, F_native^+(w) = F_phys^+(w + D).
    A native pole may cross the origin. The physical two-sided susceptibility
    remains on the QP axis including its DC limit. Only the predicted energies
    enter this transformation. A missing declaration preserves past outputs.
    """
    if frames is None:
        return grid
    if len(frames) not in (1, qp.shape[0]):
        raise ValueError("BSE resonant reference must specify one frame per structure")
    frame = _bindex(frames, qp, xp)
    ref = xp.where(frame == 2, ipa, xp.where(frame == 1, direct, qp))
    return grid.reshape(1, -1) + (qp-ref)[:, None]


def _bse_eta(value):
    value = float(value)
    if value == -1. or value == 0. or (math.isfinite(value) and value >= 1.e-5):
        return value
    raise ValueError("BSE observation width must be -1 (infer on TRAIN), 0 (full), or >= 1e-5 eV")


def _bse_observation_width(batch):
    """Metadata only. No frequencies, intensities or validation targets enter a forward."""
    eta = getattr(batch, "bse_resonant_eta_ev", None)
    default = max(0., _bse_eta(getattr(batch, "_bse_train_eta", 0.)))
    if eta is None:
        return np.array([default]) if default else None
    if torch.is_tensor(eta):
        eta = eta.detach().cpu().numpy()
    width = np.asarray(eta, dtype=float).reshape(-1)
    if (not np.isfinite(width).all() or np.any((width < 0.) & (width != -1.))
            or np.any((width > 0.) & (width < 1.e-5))):
        raise ValueError("Invalid BSE observation width metadata")
    width = np.where(width < 0., default, width)
    if not width.any():
        return None
    return width[:1] if np.all(width == width[0]) else width


def _bse_observed_kernel(centers, widths, dc, grid, edge, metal, full, eta, xp):
    # An explicit zero in a mixed batch selects full K. Give inactive
    # continuations a regular dummy width before where, never eta=0.
    valid = eta > 0.
    q = _resonant_projection(centers, widths, dc, grid, edge, metal,
                             xp.where(valid, eta, xp.ones_like(eta)), xp)
    return tuple(xp.where(valid[:, None, None], a, b) for a, b in zip(q, full))


def _exciton_channel(centers, widths, dc, grid, edge, binding, metal, residues, capacity, xp,
                     *, observation=None, sensor=None):
    """One damped bound line and a continuum anchored at the unbound pair.

    The first resonance has poles at +/- E_X - i gamma. Its constant
    damping represents a lifetime. The remaining transitions acquire
    continuum damping at E_X + E_b. Both parts share a single high
    frequency moment and the same positive-frequency observation map.
    """
    terms, views = [], []
    moment = None
    for sl in (slice(0, 1), slice(1, None)):
        line = sl.start == 0
        if not line and centers.shape[1] == 1:
            continue
        if line:
            c = edge[:, None]
            threshold = xp.zeros_like(edge)
            fraction = xp.ones_like(metal)
        else:
            c = centers[:, sl] + binding[:, None]
            threshold = edge + binding
            fraction = metal
        w, d = widths[:, sl], dc[:, sl]
        if line:
            # Factor E^2 - omega^2 before adding damping. Near the line
            # center this also avoids the continuum normalization at zero
            # wave number in the pure Lorentz limit.
            frequency = grid.reshape(1, -1, 1)
            energy = c[:, None]
            real = (energy - frequency)*(energy + frequency) + (w*w)[:, None]
            imag = 2.*w[:, None]*frequency
            strength = d*(c*c + w*w)
            factor = strength[:, None] / (real*real + imag*imag)
            pair = (real*factor, imag*factor)
        else:
            pair = _causal_interband_kernel(c, w, d, grid, threshold, fraction, xp)
        terms.append(pair)
        if capacity is not None:
            local = (strength[:, :, None]*residues[:, 0] if line else
                     _electronic_moment(c, w, d, threshold, fraction, residues[:, sl], xp))
            moment = local if moment is None else moment + local
        if observation is not None:
            views.append(_bse_observed_kernel(c, w, d, sensor, threshold, fraction, pair, observation, xp))
    if capacity is not None:
        residues = residues*_oscillator_factor(moment, capacity, xp)[:, None, None, None]

    def join(parts):
        if len(parts) == 1:
            return parts[0]
        return tuple(_bcat([p[k] for p in parts], 2, xp) for k in range(2))

    return join(terms), (join(views) if views else None), residues


def _bse_witness(grid, values, observed):
    """One positive diagonal contraction per TRAIN example.

    For a gapped, positive-pole-only archive evaluated at w+i eta,
    Im K+(0) ~ eta d Re K+/dw(0). A full real response has Im K(0)=0.
    Require a resolved DC, consistent widths and excess KK weight across
    structures. Never infer a convention from a scissor flag or a gap.
    """
    w = np.asarray(grid, float).reshape(-1)
    if len(w) < 5 or abs(w[0]) > 1.e-8 or np.any(np.diff(w) <= 0.):
        return None
    values, observed = _clean_masked_label(values, observed)
    z = np.asarray(values, float).reshape(len(w), -1, 2)
    m = observed.reshape(z.shape)
    if z.shape[1] == 9:
        z, m = z[:, ::4], m[:, ::4]
    if z.shape[1] not in (1, 3):
        return None
    keep = m.all((0, 2)) & (z[0, :, 0] > 1.e-8)
    if not keep.any():
        return None
    re, im = z[:, keep].sum(axis=1).T
    if im[0] <= 1.e-8*max(1., re[0]):
        return (0., 0.)
    h = w[1]
    slope = (re[1]-re[0])/h
    # A locally flat or already resonating first bin carries no reliable
    # Taylor coefficient. It must not supply an invented broadening.
    eta = im[0]/slope if slope > 0. else 0.
    portion = float(np.sum((im[1:-1]/w[1:-1]+im[2:]/w[2:])*np.diff(w[1:]))/(math.pi*re[0]))
    return (float(eta), portion)


def _bse_width_estimate(witnesses):
    rows = [r for r in witnesses if r is not None]
    if len(rows) < 4:
        return 0.
    eta, ratios = np.asarray(rows, float).T
    center = float(np.median(eta))
    if (center < 1.e-5 or not np.isfinite(center) or np.any((eta == 0.) & (ratios == 0.))
            or np.mean(np.abs(eta-center) <= .20*center) < .75 or np.median(ratios) < 1.35):
        return 0.
    return center


def _bse_training_width(data, cfg, labels, log):
    """Resolve AUTO before the first step. A checkpoint stores the resolved
    observation width. Evaluation never scans spectra to recover it."""
    request = _bse_eta(cfg.bse_resonant_eta_ev)
    if request >= 0. or cfg.mode == "base" or "bse_spectrum" not in labels:
        return max(request, 0.)
    def choose(rows, count):
        if len(rows) <= count:
            return rows
        return np.asarray(rows)[np.linspace(0, len(rows)-1, count, dtype=int)]
    tests = []
    if isinstance(data, (HDF5AtomicDataDataset, CompositeAtomicDataDataset)) and not isinstance(data, Mixed2DGraphDataset):
        if isinstance(data, CompositeAtomicDataDataset):
            plan, rows = data.plan.large_plan, data.large_indices
        else:
            plan, rows = data.plan, data.indices
        if len(rows):
            with h5py.File(plan.path, "r") as f:
                y = f.get("labels/bse_spectrum")
                if (y is not None and "metadata/bse_resonant_eta_ev" not in f
                        and "bse_resonant_eta_ev" not in y.attrs and "bse_resonant_eta_ev" not in f.attrs):
                    grid = f["grids/bse_energy"][:]
                    mask = f["masks/bse_spectrum"]
                    for i in choose(rows, 512):
                        m = mask[int(i)]
                        if m.any():
                            tests.append(_bse_witness(grid, y[int(i)], m))
                        if len(tests) >= 32:
                            break
    else:
        rows = np.arange(len(data))
        if isinstance(data, Mixed2DGraphDataset) and "bse" in data.archive.tables:
            table = data.archive.tables["bse"]
            ids = data.indices
            slots = rows[(ids >= 0) & (ids < len(table))]
            rows = slots[table[ids[slots]] >= 0]
        for j in choose(rows, 64):
            g = data[int(j)]
            m = getattr(g, "bse_spectrum_mask", None)
            if m is not None and bool(m.any()) and float(getattr(g, "bse_resonant_eta_ev", -1.)) < 0.:
                tests.append(_bse_witness(g.bse_energy, g.bse_spectrum, m))
            if len(tests) >= 32:
                break
    eta = _bse_width_estimate(tests)
    log(f"[{_now()}] BSE observation AUTO (TRAIN only, {sum(t is not None for t in tests)} witnesses) "
        f"eta={eta:.6g} eV. Positive eta selects the resonant projection. Explicit record metadata wins.")
    return eta


@functools.lru_cache(maxsize=12)
def _resonant_nodes(order):
    """Cubic change of variables of (0,1) onto the positive energy axis."""
    t, weight = np.polynomial.legendre.leggauss(int(order))
    u = .5*(t+1.)
    x = .1*(u/(1.-u))**3
    middle = np.sqrt(x[1:]*x[:-1])
    return x, 1.5*weight/(math.pi*u*(1.-u)), np.r_[middle[0],middle,middle[-1]]


def _resonant_projection(centers, widths, dc, grid, edge, metal, eta, xp, *, order=96):
    """Positive excitation part of the *same* causal susceptibility at z=w+i eta.

    K+(z) = K(z)/2 + z/pi int_0^inf [K(z)-K(i x)]/(x²+z²) dx.
    The apparent singularity at w=0, x=eta is removable. This divided
    difference applies to both signs of w. Subtracting just K(i eta)
    in the integrand leaves a narrow, poorly resolved structure for
    |w| << eta. The full K and its static sum rule remain unchanged.
    """
    lo, hi, span, p, base, damp, num = _interband_coefficients(
        centers, widths, dc, edge, metal, xp)
    # Upper-half-plane continuation of the averaged continuum threshold.
    # (a^3-b^3)/(a^2-b^2) = a+b-ab/(a+b) avoids cancellation.
    def imaginary(x):
        a, b = xp.sqrt(lo[:, None]+x*x), xp.sqrt(hi[:, None]+x*x)
        shift = (2./3.)*(a+b-a*b/(a+b))
        return num[:, None]/(base[:, None]+(x[:, :, None]/centers[:, None])**2
                + damp[:, None]*((1.-p)*shift+p*x)[:, :, None])

    eta = eta.reshape(-1, 1)
    w = grid.reshape(1, -1) if grid.ndim == 1 else grid
    w2 = w*w
    yy = 2.*eta*w

    def root(t):
        r = t[:, None]+eta*eta-w2
        d = xp.sqrt(.5*(xp.sqrt(r*r+yy*yy)+xp.abs(r)))
        # Principal sqrt of t - (w+i eta)^2, with no difference of near equals.
        h = yy/(2.*d)
        return xp.where(r>=0., d, xp.abs(h)), xp.where(r>=0., -h, xp.where(w<0., d, -d))

    ar, ai = root(lo)
    br, bi = root(hi)
    sr, si, pr, pi = ar+br, ai+bi, ar*br-ai*bi, ar*bi+ai*br
    inv = 1./(sr*sr+si*si)
    qr = (2./3.)*(sr-(pr*sr+pi*si)*inv)
    qi = (2./3.)*(si-(pi*sr-pr*si)*inv)
    r = (base[:, None] + ((eta*eta-w2)[:, :, None]/centers[:, None]**2)
         + damp[:, None]*((1.-p)*qr+p*eta)[:, :, None])
    j = yy[:, :, None]/centers[:, None]**2+damp[:, None]*(p*w-(1.-p)*qi)[:, :, None]
    f = num[:, None]/(r*r+j*j)
    nodes, measure, middle = _resonant_nodes(order)
    nodes = _barray(nodes, centers, xp)
    # Keep the imaginary-axis query between nodes even when its energy
    # is extremely small. Only the observation resolution sets this
    # scale. The material parameters never enter the quadrature mesh.
    ix = xp.sum(eta > nodes[None, :], axis=1)
    x = (eta/_barray(middle, centers, xp)[ix][:, None])*nodes[None, :]
    k0 = imaginary(eta)
    change = imaginary(x)-k0
    weight = _barray(measure, centers, xp)[None, None, :]
    x = x[:, None, :]
    plus, minus = eta[:, :, None]+x, eta[:, :, None]-x
    half = .5*x*weight
    pos, neg = half/(w2[:, :, None]+plus*plus), half/(w2[:, :, None]+minus*minus)
    cr, ci = (pos+neg)*w[:, :, None], -(pos*plus+neg*minus)
    ar = cr.sum(-1)[:, :, None]
    ai = ci.sum(-1)[:, :, None]
    real, imag = r*f, j*f
    return (.5*real + ar*(real-k0) - ai*imag - cr@change,
            .5*imag + ar*imag + ai*(real-k0) - ci@change)


def _shg_frequency_products(centers, widths, dc, grid, edge, metal, xp, *, collective=None, drive=None, sensor=None, resolved=False):
    """A low-rank, retarded three-propagator model of SHG.

    The outgoing transition p does not in general coincide with both
    virtual intermediate states. Quadrature over the incoming manifold
    defines the common pump coordinate. Positive weights proportional
    to the pole energy approximate dE on a logarithmic mesh. J(0)=1, so
    the static residue remains dc_p^3. Both new products decay as w^-6.
    The stored convention keeps old SHG fits on their original kernels.
    """
    def oscillator(energy, width):
        return xp.stack(_causal_interband_kernel(centers, widths, dc, energy, edge, metal, xp,
                                                sensor=width), axis=-1)

    # Second harmonic generation probes (-2z,z,z), z = w + i*eta.
    # The output leg therefore sees 2*eta. The material DC limit and
    # intrinsic lifetime parameters are left unchanged.
    first = oscillator(grid, sensor)
    second = oscillator(2.*grid, None if sensor is None else 2.*sensor)
    if drive is not None:
        # Low-rank cubic potential T_ijk,p X_pi Y_j Y_k, with
        # Y = sum_p w_p X_p/DC_p. Differentiate all three legs.
        # A_p = K_p(2w) J(w)^2, B_p = K_p(w) J(w) J(2w).
        # The symmetric part sees (A+2B)/3. For the mixed sector,
        # T_ijk + T_jik + T_kij = 0, so only A-B survives.
        # Both weights are retarded. No modulus or phase conjugation.
        exp = torch.exp if xp is torch else _mlx_exp
        strength = centers*exp(4.*xp.tanh(.25*drive))
        def channel(mass):
            coeff = mass/(dc*xp.sum(mass, axis=1, keepdims=True))
            def virtual(pair):
                return xp.sum(pair*coeff[:, None, :, None], axis=2, keepdims=True)
            a, b = virtual(first), virtual(second)
            out = _optical_multiply(second, _optical_multiply(a, a, xp), xp)
            inc = _optical_multiply(first, _optical_multiply(a, b, xp), xp)
            d = dc[:, None, :, None]
            return (out+2.*inc)*(d*d/3.), (out-inc)*d

        primary = channel(strength)
        if not resolved:
            return primary
        # Normalized spectral moments of the SAME positive measure.
        # Weighting by E^-2 emphasizes the static part, E^2 its high-energy
        # tail. A common energy-unit conversion divides out of each ratio.
        # Each new susceptibility subtracts the primary path, hence has no
        # static component. All six propagators retain their retarded poles.
        e2 = centers*centers
        return primary,channel(strength/e2),channel(strength*e2)
    incoming = _optical_multiply(first, first, xp)
    mixed = first
    if collective is not None:
        coeff = centers/(dc*xp.sum(centers, axis=1, keepdims=True))
        virtual = xp.sum(first*coeff[:, None, :, None], axis=2, keepdims=True)
        common = _optical_multiply(virtual, virtual, xp)*dc[:, None, :, None]
        incoming = xp.where(collective > 0, common*dc[:, None, :, None], incoming)
        mixed = xp.where(collective > 0, common, mixed)
    return (_optical_multiply(second, incoming, xp),
            _optical_multiply(second - first, mixed, xp))


def _shg_retarded_width(batch):
    return _retarded_width(batch,"shg_retarded_eta_ev","SHG pump")


def _linear_retarded_width(batch):
    return _retarded_width(batch,"linear_retarded_eta_ev","Linear")


def _retarded_width(batch,key,name):
    """An explicit instrument width is optional. Old archives retain the real-axis view."""
    width = getattr(batch,key,None)
    if width is None:
        return None
    a = np.asarray(_mlx_numpy_of(width),dtype=float).reshape(-1)
    # The graph may have rounded the minimum width to the FP32 value immediately below it.
    if np.any(a == float(np.float32(1.e-5))):
        a = np.where(a == float(np.float32(1.e-5)), 1.e-5, a)
    if not np.isfinite(a).all() or np.any((a<0.) | ((a>0.) & (a<1.e-5))):
        raise ValueError(f"{name} width must be 0 or at least 1e-5 eV")
    return (a[:1] if np.all(a==a[0]) else a) if a.any() else None


_LINEAR_VIEWS = ("ipa_observable_spectrum", "rpa_interband_observable_spectrum",
                 "rpa_observable_spectrum", "linear_observable_dc")


def _linear_observation_views(eta, physical, grids, poles, edge, metal, residues,
                              reaction, vertices, drude, project, xp, *, paired=False, explicit=False):
    """Evaluate at z=w+i eta before dynamic screening and dimension reduction.

    Native DC and the continuation at i eta are different measurements.
    Keep both. A zero-width row must be byte-identical to an unshifted
    calculation even when batched with broadened rows. Do not smear a
    pre-integrated oscillator table or broaden the Drude term twice.
    """
    if eta is None:
        return {}
    if explicit:
        raise ValueError("Set the electronic solver width on explicit transitions. "
                         "linear_retarded_eta_ev applies to continuum poles only.")
    if len(eta) not in (1,len(edge)):
        raise ValueError("Missing linear width for part of the batch")
    theta = _barray(eta,edge,xp)
    positive = theta>0.
    sensor = xp.where(positive,theta,.01)
    def select(value,key):
        if len(eta)==1:
            return value
        return xp.where(positive.reshape((-1,)+(1,)*(value.ndim-1)),value,physical[key])
    def evaluate(grid,ladder):
        real,imag = _causal_interband_kernel(*ladder,grid,edge,metal,xp,sensor=sensor)
        kernel = xp.stack((real,imag),axis=-1)
        return kernel,xp.einsum("bfpc,bpij->bfijc",kernel,residues)
    zero=xp.zeros_like(edge[:1])
    grid=grids.get("rpa")
    axis=zero if grid is None else (torch.cat if xp is torch else mx.concatenate)((zero,grid.reshape(-1)))
    kernel,bare=evaluate(axis,poles["rpa"])
    inter=bare
    if reaction is not None:
        moments=None if vertices is None else xp.einsum("bfpc,bpuij->bfuijc",kernel,vertices)
        inter=_ipa_material_screen(bare,reaction,xp,moments)
    projected=project(inter)
    out={"linear_observable_dc":select(projected[:,0,...,0],"static_polarizability_reduced")}
    if grid is not None:
        interband=projected[:,1:]
        out["rpa_interband_observable_spectrum"]=select(interband,"rpa_interband_spectrum")
        total=interband
        if drude is not None:
            gamma,weight,parallel=drude
            dr,di=_retarded_drude(grid,gamma,weight,sensor[:,None])
            increment=xp.stack((dr,di),axis=-1)[:,:,None,None,:]*parallel[:,None,:,:,None]
            total=project(inter[:,1:]+increment)
        out["rpa_observable_spectrum"]=select(total,"rpa_spectrum")
    if "ipa" in grids:
        y=bare[:,1:] if paired and grid is not None else evaluate(grids["ipa"],poles["ipa"])[1]
        out["ipa_observable_spectrum"]=select(project(y),"ipa_spectrum")
    return out


def _static_label_response(out,batch):
    intrinsic=out.get("static_polarizability_reduced")
    if intrinsic is None or "linear_observable_dc" not in out:
        return intrinsic
    linked=torch.as_tensor(getattr(batch,"static_from_linear_spectrum",False),
                           device=intrinsic.device,dtype=torch.bool).reshape(-1,1,1)
    return torch.where(linked,out["linear_observable_dc"],intrinsic)


def _shg_pole_response(centers,widths,dc,grid,edge,metal,residues,collective,drive,xp,*,sensor=None,mix=None):
    resolved = mix is not None and drive is not None
    paths = _shg_frequency_products(centers,widths,dc,grid,edge,metal,xp,
                                    collective=collective,drive=drive,sensor=sensor,resolved=resolved)
    def contract(pair,r):
        return (xp.einsum("bfpc,bpijk->bfijkc",pair[0],r[:,:,0])
                + xp.einsum("bfpc,bpijk->bfijkc",pair[1],r[:,:,1]))
    if not resolved:
        return contract(paths,residues)
    primary = paths[0]
    y = contract(primary,residues)
    # Transform the small real rank-three amplitudes, not a frequency by
    # frequency pair tensor. Odd parity and permutation sectors never mix.
    for j,path in enumerate(paths[1:]):
        diff = (path[0]-primary[0],path[1]-primary[1])
        r = xp.einsum("pq,bqtijk->bptijk",mix[j],residues)
        y = y + contract(diff,r)
    return y


def _shg_sensor_view(physical,eta,apply,grid,xp,*,explicit=False):
    if len(eta) not in (1,len(physical)):
        raise ValueError("Missing pump width for part of the batch")
    if explicit:
        raise ValueError("SHG pump broadening on continuum poles cannot be stacked with a transition-grid readout")
    a = _barray(eta,grid,xp)
    # Zero-width rows use the physical branch, including exactly at a
    # continuum endpoint. Never differentiate sqrt(0) in an unused branch.
    shifted = apply(xp.where(a>0.,a,.01))
    return shifted if len(eta)==1 else xp.where((a>0.).reshape(-1,1,1,1,1,1),shifted,physical)


def _shg_gap_scale(edge, raw_power, xp):
    sigmoid = torch.sigmoid if xp is torch else _mlx_sigmoid
    fraction = 2.5 * sigmoid(raw_power)
    power = xp.where(fraction < .5, .5, fraction)
    return (edge * edge + .25) ** (-.5 * power)


def _retarded_drude(grid, gamma, weight, resolution=0.):
    """Intrinsic Drude pole or its continuation to z = omega + i eta.

    For eta=0 and omega=0 return the regular term after subtracting
    i D/(gamma z). The coefficient D/gamma is the finite transport limit
    of omega Im(alpha). A specified measurement width enters only once.
    """
    w = grid.reshape(1, -1)
    xp = torch if isinstance(w, torch.Tensor) else mx
    width = gamma[:, None] + resolution
    square = w*w + resolution*resolution
    zero = square == 0.
    pole = xp.where(zero, xp.ones_like(square), square)
    regular = weight[:, None] / (w*w + width*width)
    real = xp.where(zero, -regular, regular * ((resolution*width - w*w)/pole))
    imag = regular * (w/pole) * (resolution + width)
    return real, imag



_OPTICAL_EXTENSION_NAMES = ("bse_bank", "bse_gain", "shg_bank", "nlo_gap_power_raw",
                            "drude_gamma", "drude_scale", "bse_gain_perp")


def _bse_residues(residues, gain_raw, perp_raw, perpendicular, xp):
    """A positive congruence scales transverse oscillator strength and preserves mixed components."""
    exp = torch.exp if xp is torch else _mlx_exp
    base = exp(4. * xp.tanh(gain_raw / 4.))[:, :, None, None] * residues
    # T = I + (sqrt(g_perp) - 1) P_perp. P_perp is zero for unsplit 0D/3D geometries.
    delta = (exp(2. * xp.tanh(perp_raw / 4.)) - 1.)[:, :, None, None] * perpendicular[:, None]
    left = base + delta @ base
    return left + left @ delta


def _site_population(values, atoms):
    """A nonnegative, dimensionless, independent site measure, never a target.

    A zero row requests the learned attention alone. Cancel an arbitrary
    common unit before conversion to FP32 and before summing over sites.
    """
    a=np.asarray(values)
    if (a.dtype.kind not in "iuf" or a.shape not in ((atoms,), (atoms,1)) or
            not np.isfinite(a).all() or (a<0).any()):
        raise ValueError("band_edge_projection needs one finite nonnegative weight per atom")
    p=a.astype(np.float64,copy=False).reshape(-1)
    peak=p.max(initial=0.)
    if not peak:
        return np.zeros_like(p)
    p=p/peak
    return p/p.sum()


def _band_edge_projection(batch, features):
    """Optional inference-time, nonnegative atomic populations from a band solver."""
    value = getattr(batch, "band_edge_projection", None)
    if value is None and getattr(batch, "band_teacher", None) is not None:
        value = batch.band_teacher.get("band_edge_projection")
    if value is None:
        return None
    projection = torch.as_tensor(value, device=features.device, dtype=features.dtype).detach()
    if (projection.numel() != len(features) or not torch.isfinite(projection).all()
            or (projection < 0).any()):
        raise ValueError("band_edge_projection requires one finite nonnegative population per atom")
    return projection.reshape(-1, 1)


_SHELL_DESCRIPTOR_SIZE = 11
_ENVIRONMENT_WIDTH = 3*_SHELL_DESCRIPTOR_SIZE + 3


@functools.lru_cache(maxsize=1)
def _neutral_shell_table():
    """Smooth readouts can use neutral-atom shell filling as a *descriptor*.

    Madelung order is only a coordinate. It predicts neither the ionic
    configuration nor the number of occupied bands of a pseudopotential.
    No fitted elemental gaps or per-material constants enter this table.
    """
    from ase.data import covalent_radii
    order = sorted((n+l, n, l) for n in range(1, 8) for l in range(min(n, 4)))
    table = np.zeros((119, 1+_SHELL_DESCRIPTOR_SIZE))
    for z in range(1, 119):
        remaining, period, fill = z, 0, {}
        for _, n, l in order:
            if not remaining:
                break
            size = 2*(2*l+1)
            period = max(period, n)
            fill[n, l] = min(size, remaining)/size
            remaining -= min(size, remaining)
        occ = [fill.get((period-max(0, l-1), l), 0.) for l in range(4)]
        radius = float(covalent_radii[z])
        table[z] = [radius, *(2.*q-1. for q in occ), *(4.*q*(1.-q) for q in occ),
                    (period-4.)/2., (math.sqrt(z)-5.)/3., (radius-1.45)/.6]
    return table


def _optical_quintic(distance, radius, xp):
    """Same C2 window as the core, with a well-conditioned near-field evaluation.

    Odd multiplets use T_n(2 f - 1). A few ulps in f near one can
    dominate a weak difference of two polar environments. Compute the
    *smaller* tail directly and reflect about 1/2. At the join select
    one entire analytic branch, including its nonzero first derivative.
    In particular, minimum(x, 1-x) would cancel that derivative.
    """
    x = xp.clip(distance/max(1.e-12, radius), 0., 1.)
    lower = x < .5
    t = xp.where(lower, x, 1.-x)
    a = 1.-t
    tail = t*t*t*(1.+a*(3.+6.*a))
    return xp.where(lower, 1.-tail, tail)

def _shell_environment(s, z, distance, cutoff, src, dst, reduce, xp):
    """Invariant contrast and second moment of the local chemical environment.

    Distance in units of the sum of covalent radii. The smooth contact
    factor multiplies the original cutoff. A central unit of weight keeps
    isolated atoms and coordination changes regular. No batch statistics.
    """
    index = z.reshape(-1)
    table = _barray(_neutral_shell_table(), s, xp)
    atom = table[xp.where((index > 0) & (index < 119), index, 0)]
    x = atom[:, 1:]
    if not distance.shape[0]:
        a = xp.zeros_like(x)
        degree = contact = mean = a[:, :1]
        first = second = a
    else:
        ratio = distance/(atom[src, 0]+atom[dst, 0]+1.e-3)
        sq = ratio*ratio
        w = cutoff/(1.+sq*sq*sq)
        diff = x[dst]-x[src]
        weighted = w[:, None]*diff
        y = reduce(_bcat((w[:, None], cutoff[:, None], (w*(ratio-1.))[:, None],
                          weighted, weighted*diff), 1, xp))
        contact, degree = y[:, :1], y[:, 1:2]
        mean = y[:, 2:3]/(1.+contact)
        first = y[:, 3:3+x.shape[1]]/(1.+contact)
        second = y[:, 3+x.shape[1]:]/(1.+contact)
    log = xp.log1p
    return _bcat((x, first, second-.2, log(contact)-.75, log(degree)-1.5, 3.*mean), 1, xp)


def _optical_contact(s, z, distance, cutoff, src, dst, reduce, matrix, xp, *, nonlinear=None):
    """Share chemical moments, not a common ionic charge for even and odd response.

    A difference of site weights on opposite directed bonds controls
    the odd tensor. An extra scalar channel can change this difference
    without moving a linear resonance or the static electronic response.
    """
    if z is None or matrix is None:
        return s, None
    phi = _shell_environment(s, z, distance, cutoff, src, dst, reduce, xp)
    return s + 4.*(phi @ matrix), None if nonlinear is None else 4.*(phi @ nonlinear)


def _optical_attention(s, mean, logits, gate, population, segment_sum, expand, xp):
    """Four intensive invariant heads. Only scalars weight the original features.

    Bound logits before exponentiation. Divide by a separate partition function
    per graph and head. A missing or all-zero band population uses learned
    attention alone. No division by a global atom count or dependence on padding.
    """
    exp = torch.exp if xp is torch else _mlx_exp
    weights = exp(8. * xp.tanh(logits / 8.))
    if population is not None:
        active = expand(segment_sum(population)) > 0
        weights = weights * xp.where(active, population, xp.ones_like(population))
    normalized = weights / expand(segment_sum(weights))
    attended = segment_sum(normalized[:, :, None] * s[:, None, :])
    delta = (attended - mean[:, None, :]) * xp.tanh(gate)[None, :, None]
    return mean + (delta.sum(dim=1) if xp is torch else mx.sum(delta, axis=1)) / gate.shape[0]


_INLINE_OPTICAL_NAMES=("inline_pop_gate","vel_gate","bright_gate","jdos_to_poles.weight")


def _inline_pool(s,pooled,context,gate,segment_sum,expand,xp):
    """Two separately mass-normalized edge populations with an identity bypass."""
    op=_ArrayOps(xp,s)
    p=op.concat((context.edge_pop_v,context.edge_pop_c),1)
    den=segment_sum(p)
    p=p/expand(xp.where(den>0.,den,xp.ones_like(den)))
    shift=segment_sum(p[:,:,None]*(s-expand(pooled))[:,None,:])
    return pooled+.5*op.sum(xp.tanh(gate)[None]*shift,1)


def _inline_offsets(context,weight,gate,xp):
    """Bound the log-step correction. No change of energy zero, width or order."""
    op=_ArrayOps(xp,weight)
    # The trace and histogram use A^2/site. Unit regularizer = 1 A^2/site.
    j=context.bright_hist
    j=j/(1.+op.sum(j,1)[:,None])
    energy=context.bright_energy_ev
    ref=(energy-1.)/(energy+1.)
    return 2.*xp.tanh(.5*(j@weight.T+op.sum(j,1)[:,None]*ref[:,None]*gate[None]))


def _inline_congruence(residues,context,gate,xp):
    """A positive matrix on each pole index, invariant to the optical frame."""
    op=_ArrayOps(xp,residues)
    M=context.vel_moment
    eye=op.eye(3)
    tr=op.sum(M*eye,(-2,-1))[:,None,None]
    A=(M-(tr/3.)*eye)/(1.+tr)
    # Singular values lie between 1/3 and 5/3. Expand (I+D) R (I+D)^T
    # so the bypass is exact even in mixed-precision GEMMs.
    D=xp.tanh(gate)[None,:,None,None]*A[:,None]
    left=D@residues
    return residues+(left+op.T(left))+left@op.T(D)


def _inline_ladder(packed,offset,xp):
    if offset is None:
        return packed
    return _bstack((packed[:,0]+offset,packed[:,1]),1,xp)


def _ipa_material_field(alpha, residues, dc, count, perpendicular, raw, xp):
    """Positive local-field kernel in inverse cell-polarizability units.

    For one and the same electronic Hamiltonian, A is the bare electric
    dipole response and A_scr = A (1 + D A)^-1. A frequency-independent
    PSD D is a low-rank electrostatic approximation, not a fit of a second
    unrelated spectrum. It preserves the leading high-frequency moment,
    passivity and reciprocity, and A_scr(0) <= A(0) in Loewner order.
    Normalize in the *extensive* frame. Parallel replication scales D as
    1/N, with no dependence on a vacuum height or an external photon mesh.
    """
    sp = torch.nn.functional.softplus if xp is torch else _mlx_softplus
    eye = _ArrayOps(xp, alpha).eye(3)
    unit = (alpha[:, 0, 0]+alpha[:, 1, 1]+alpha[:, 2, 2])/3. + .01*count
    unit = unit[:, None, None]
    # The invariant per-pole gates allow anisotropy also for finite
    # clusters and bulk. Each residue is a positive Gram matrix.
    weights = dc*sp(raw[:, 2:]-3.)
    shape = xp.sum(weights[:, :, None, None]*residues, axis=1)/unit
    iso = sp(raw[:, 0]-2.)[:, None, None]
    depol = sp(raw[:, 1])[:, None, None]
    return (iso*eye[None] + depol*perpendicular + shape)/unit


def _ipa_modal_vertices(residues,dc,raw,xp):
    """Microscopic dipoles on the same transitions as the external field.

    With A = sum_p K_p R_p, a real projected charge vertex (1+u_p)
    gives mixed response L=A+C and charge response M=A+2C+G. Here C and
    G use the u and u² moments respectively. Remove their scale freedom
    against D by centering u on the oscillator-weighted static trace.
    """
    mass = dc*(residues[:,:,0,0]+residues[:,:,1,1]+residues[:,:,2,2])
    full = xp.sum(mass,axis=1,keepdims=True)
    v = xp.tanh(raw)
    u = v-xp.sum(mass*v,axis=1,keepdims=True)/xp.where(full>0.,full,1.)
    return xp.stack((u,u*u),axis=2)[:,:,:,None,None]*residues[:,:,None]


def _ipa_modal_static(alpha,D,vertices,dc,xp):
    if vertices is None:
        return _ipa_screen_alpha(alpha,D,xp)
    extra = xp.einsum("bp,bpuij->buij",dc,vertices)
    value = _ipa_material_screen(_bpair(alpha,xp)[:,None],D,xp,_bpair(extra,xp)[:,None])
    return value[:,0,...,0]


def _ipa_material_screen(a, D, xp, moments=None):
    """Solve the retarded Dyson equation on both quadratures before projection.

    Eliminating a charge channel with positive Coulomb energy adds a
    PSD stiffness in oscillator space. This preserves passivity and the
    leading 1/z² moment. Evaluate A - L (I+D M)^-1 D L without subtracting
    two large, nearly equal susceptibilities when the field is strong.
    The alternative form uses M-L=C+G and L-A=C. Matrix order matters.
    """
    if D is None:
        return a
    if moments is None:
        ans = _ipa_mm(a, _ipa_reaction(a, D, xp), xp)
    else:
        C,G = moments[:,:,0],moments[:,:,1]
        L,P = a+C,C+G
        ans = _ipa_mm(L, _ipa_reaction(L+P, D, xp), xp)
        ans = ans + (_ipa_mm(ans, _ipa_mm(_bpair(D,xp)[:,None],P,xp),xp)-C)
    # At zero magnetic field this electric-dipole response is symmetric,
    # not Hermitian. A conjugation here would erase the absorption.
    return .5*(ans+xp.swapaxes(ans, -3, -2))


def _matching_linear_grids(grids):
    return ("rpa" in grids and "ipa" in grids and
            torch.equal(torch.as_tensor(grids["rpa"]).reshape(-1),
                        torch.as_tensor(grids["ipa"]).reshape(-1)))
