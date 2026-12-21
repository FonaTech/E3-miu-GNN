

@dataclass(frozen=True)
class CollectiveOpticalResidues:
    """Optional direct-RPA or adiabatic local fields in a reciprocal insulating frame.

    This is an offline electronic reduction, independent of the photon
    samples and of any optical observations. The live Torch and MLX paths
    evaluate the same retarded pole pairs as for the independent particles.
    Never apply it to an excitonic spectrum or screen the result twice.
    """
    energy: np.ndarray
    linear: np.ndarray
    nonlinear: np.ndarray
    min_eta: float
    edge_ev: float
    fingerprint: str
    schema: str = "direct-rpa-v1"
    current_moment: Optional[np.ndarray] = None
    # Older archives lack the distinction between full and projected modes.
    projected: Optional[bool] = None

    @staticmethod
    def required_edge(grids, xp=np):
        """Largest energy in any driven leg. Both SHG legs must be covered."""
        width = 0.
        for name, factor in (("rpa",1.),("shg",2.)):
            w = grids.get(name)
            if w is None or not len(w):continue
            peak = xp.max(xp.abs(w))
            val = float(peak) if xp is np else _ipa_ordinate(peak,xp)
            if not math.isfinite(val):
                raise ValueError("Nonfinite photon energy in microscopic response")
            width = max(width,factor*val)
        return width

    def check_window(self, required):
        if self.projected is False or required<=self.edge_ev*(1.+1.e-7):return
        msg=(f"Microscopic response requires {required:.8g} eV including twice the SHG photon energy. "
             f"The electronic reduction covers {self.edge_ev:.8g} eV. Rebuild response vertices "
             "with a larger edge_ev and verify convergence, or supply a complete mode basis.")
        if self.projected is None:
            warnings.warn("Legacy archive with undeclared projection. "+msg, RuntimeWarning, stacklevel=2)
        else:
            raise ValueError(msg)

    def _hash_window(self,h):
        if self.projected is not None:
            h.update(b"projected" if self.projected else b"complete")

    @classmethod
    def from_modes(cls, poles, dipole, even, odd, *, occupancy_weight, fingerprint,
                   min_eta, edge_ev, third_vertex=None, mixed_vertex=None, current_moment=None, projected=None):
        """Package collective vertices in a complete, reciprocal bundle.

        poles are squared eV. dipole projects the optical drive onto the
        normal modes. The first three even and odd vertices are the projected
        position operator (including i d/dk in a Bloch frame). The remaining
        vertices are the respective induced potentials. Odd mode amplitudes
        carry a factor of frequency, removed from the supplied vertices.
        occupancy_weight = spin multiplicity divided by the number of k points.
        For a static adiabatic energy functional pass the third derivative
        of the interaction energy with respect to three *unweighted* real
        mode densities as third_vertex. The quadratic kernel must already
        be included in the modes and in all three screened legs.

        For a quadratic nonlocal response, mixed_vertex[a,i,j] is the
        matrix element of the current potential of mode a between even
        mode i and odd mode j. Provide the six independent entries of its
        high-frequency moment correction (eV squared times angstrom cubed).
        """
        seq = (poles,dipole,even,odd)
        if any(np.iscomplexobj(v) for v in seq):
            raise ValueError("Realify time-reversed partners before the collective reduction")
        p,f,x,y = [np.asarray(v, np.float64) for v in seq]
        n = len(p)
        if (p.shape!=(n,) or not n or np.any(p<=0.) or f.shape!=(n,3)
                or x.shape!=(n+3,n,n) or x.shape!=y.shape
                or any(not np.isfinite(v).all() for v in (p,f,x,y))
                or not (0.<occupancy_weight<=2. and 0.<min_eta<edge_ev)
                or any(not np.allclose(v,v.swapaxes(-1,-2),atol=1.e-11,rtol=1.e-10) for v in (x,y))):
            raise ValueError("Invalid direct-RPA mode normalization, energies or coupled vertices")
        scheme="direct-rpa-v1"
        cubic=None
        if third_vertex is not None:
            z=np.asarray(third_vertex)
            if (np.iscomplexobj(z) or z.shape!=(n,n,n) or not np.isfinite(z).all()
                    or any(not np.allclose(z,z.swapaxes(i,i+1),atol=1.e-10,rtol=1.e-9) for i in (0,1))):
                raise ValueError("The adiabatic third energy derivative must be real and fully symmetric")
            cubic=-(2.*occupancy_weight)**2*z.astype(np.float64,copy=False)
            scheme="adiabatic-v1"
        if (mixed_vertex is None) != (current_moment is None):
            raise ValueError("Current vertices and oscillator correction must be supplied together")
        if mixed_vertex is not None:
            mixed, moment = np.asarray(mixed_vertex),np.asarray(current_moment)
            if (mixed.shape!=(n,n,n) or moment.shape!=(6,) or np.iscomplexobj(mixed)
                    or np.iscomplexobj(moment) or not np.isfinite(mixed).all() or not np.isfinite(moment).all()):
                raise ValueError("Invalid time-odd modes or oscillator correction")
            # The three legs carry (-2z,z,z). Folding both mixed contractions
            # into the z^2 coefficient preserves exchange of the two inputs.
            y = y.copy()
            y[3:] -= mixed.transpose(1,0,2)+mixed.transpose(1,2,0)
            current_moment = moment.astype(np.float64,copy=True)
            scheme = "adiabatic-current-v1"
        e,l,b = _field_residues(p,f,x,y,float(min_eta),cubic=cubic)
        return cls(e,np.ascontiguousarray(l*(occupancy_weight*COULOMB_EV_ANGSTROM)),b*(occupancy_weight*_IPA_C2),
                   float(min_eta),float(edge_ev),fingerprint,scheme,current_moment,projected)

    @classmethod
    def from_orbitals(cls, levels, position, coulomb, occupied, *, fingerprint,
                      min_eta=.08*math.exp(-2.), edge_ev=16., order=12, spin=2,
                      xc_kernel=None, xc_cubic=None, xc_current=None):
        """Closed-shell real localized orbitals with complete position matrices.

        Supply orthonormal eigenlevels in eV, r[a,i,j] in angstrom, and
        Coulomb integrals (pq|ia) in eV, i occupied, a empty. This constructor
        requires a bounded position operator. Use from_modes for extended
        crystals with periodic Berry connections. No optical grid is input.

        Optional adiabatic functional derivatives refer to the *same*
        stationary density. xc_kernel is the f_xc matrix in the shape
        and units of coulomb. xc_cubic(M) returns the third variation
        of the energy contracted with the columns of M. M has one row
        per real (occupied,empty) transition density and includes sqrt(eV).
        Both inputs are required together. No XC term is inferred from a gap.

        Optional xc_current[p,q,i,a] is the real time-odd kernel, half
        the potential induced by |a><i|-|i><a| (spin-summed density).
        Supply the even part in xc_kernel. The current dependence must be
        quadratic in the density matrix, as for fixed exact exchange.
        This is not a current-dependent semilocal functional with extra
        mixed third derivatives. Complex spinor orbitals require another
        representation.
        """
        n, x, t = cls._localized_frame(levels, position, occupied, spin, order)
        nb = len(x[0])
        J = np.asarray(coulomb)
        if (np.iscomplexobj(J) or J.shape!=(nb,nb,n,nb-n)
                or not np.isfinite(J).all()
                or not np.allclose(J,J.swapaxes(0,1),atol=1.e-10,rtol=1.e-10)):
            raise ValueError("Invalid localized Coulomb metric")
        J = J.astype(np.float64,copy=False)
        K = J[:n,n:].reshape(len(t),len(t))
        if not np.allclose(K,K.T,atol=1.e-10,rtol=1.e-10):
            raise ValueError("Non-reciprocal Coulomb matrix")
        K = .5*(K+K.T)
        if np.linalg.eigvalsh(K).min() < -1.e-10*max(1.,abs(K).max()):
            raise ValueError("Attractive modes cannot serve as a direct Hartree kernel")
        if (xc_kernel is None)!=(xc_cubic is None):
            raise ValueError("Adiabatic SHG needs both the second and third derivatives of the energy")
        if xc_kernel is not None:
            u=np.asarray(xc_kernel)
            if (np.iscomplexobj(u) or u.shape!=J.shape or not np.isfinite(u).all()
                    or not np.allclose(u,u.swapaxes(0,1),atol=1.e-10,rtol=1.e-10)
                    or not callable(xc_cubic)):
                raise ValueError("Invalid adiabatic microscopic response input")
            v=u[:n,n:].reshape(len(t),len(t))
            if not np.allclose(v,v.T,atol=1.e-10,rtol=1.e-10):
                raise ValueError("The XC Hessian must be self-adjoint")
            J=J+u
            K=K+.5*(v+v.T)
        D = L = None
        if xc_current is not None:
            L = np.asarray(xc_current)
            if (xc_kernel is None or np.iscomplexobj(L) or L.shape != J.shape
                    or not np.isfinite(L).all()
                    or not np.allclose(L,-L.swapaxes(0,1),atol=1.e-10,rtol=1.e-10)):
                raise ValueError("Expected a real antisymmetric current kernel and its even companion")
            # x_ia=(P_ai+P_ia)/2, y_ia=(P_ai-P_ia)/2.
            # z x = T y and z y = C x + d. C=A+B, T=A-B.
            D = 2.*spin*L[n:,:n].swapaxes(0,1).reshape(len(t),len(t))
            if not np.allclose(D,D.T,atol=1.e-10,rtol=1.e-10):
                raise ValueError("The transition current metric must be self-adjoint")
            D = .5*(D+D.T)
        def induced(u, odd):
            v = L if odd else J
            return (2.*spin*(v.reshape(nb*nb,-1)@u)).T.reshape(-1,nb,nb)

        return cls._localized_response(n,x,t,K,D,induced,xc_cubic,spin,order,edge_ev,min_eta,fingerprint)

    @staticmethod
    def _localized_frame(levels, position, occupied, spin, order):
        if any(np.iscomplexobj(x) for x in (levels,position)):
            raise ValueError("The localized optical constructor requires real orbitals")
        e,x = [np.asarray(v,np.float64) for v in (levels,position)]
        n,nb = int(occupied),e.size
        if (not 0<n<nb or n!=occupied or e.shape!=(nb,) or x.shape!=(3,nb,nb)
                or spin not in (1,2)
                or (order is not None and (not isinstance(order,int) or order<2))
                or not np.isfinite(e).all() or not np.isfinite(x).all()
                or not np.allclose(x,x.swapaxes(1,2),atol=1.e-10,rtol=1.e-10)):
            raise ValueError("Invalid localized electronic frame or occupation")
        t = (e[None,n:]-e[:n,None]).reshape(-1)
        if np.any(t<=_IPA_DEG_EV):
            raise ValueError("Collective optical poles require a separated occupied space")
        return n,x,t

    @classmethod
    def from_hessians(cls, levels, position, occupied, density_hessian, current_hessian,
                      potential, *, xc_cubic, fingerprint, min_eta=.08*math.exp(-2.),
                      edge_ev=16., order=12, spin=2):
        """Localized adiabatic reduction without a (bands,bands,occ,empty) tensor.

        Provide A+B and A-B in eV, with the empty orbital varying fastest.
        potential(dP, odd) returns the first variation of the one-body
        operator (eV) in the real eigenframe. dP has shape (modes, nb, nb)
        and includes the spin factor. For odd=True the imaginary unit
        has been divided out of both argument and result. Use the same
        stationary functional as for the Hessians and xc_cubic (see
        from_orbitals). A quadratic functional has a zero cubic vertex.
        Only retained modes enter the callback. No frequency samples or
        optical reference data enter the reduction.
        """
        n,x,t = cls._localized_frame(levels,position,occupied,spin,order)
        if not callable(potential) or not callable(xc_cubic):
            raise ValueError("An induced potential and a third variation are required")
        def response(metric):
            v = np.asarray(metric)
            if (np.iscomplexobj(v) or v.shape!=(len(t),len(t)) or not np.isfinite(v).all()
                    or not np.allclose(v,v.T,atol=1.e-10,rtol=1.e-10)):
                raise ValueError("Expected real symmetric transition Hessians in eV")
            v = v.astype(np.float64,copy=False)
            a = .5*(v+v.T)
            a[np.diag_indices(len(t))] -= t
            return a

        nb = x.shape[1]
        K,D = response(density_hessian)/(2.*spin),response(current_hessian)
        def induced(u, odd):
            p = np.zeros((u.shape[1],nb,nb))
            p[:,n:,:n] = spin*u.T.reshape(len(p),n,-1).swapaxes(1,2)
            p[:,:n,n:] = (-1. if odd else 1.)*p[:,n:,:n].swapaxes(1,2)
            v = np.asarray(potential(p,odd))
            if (np.iscomplexobj(v) or v.shape!=p.shape or not np.isfinite(v).all()
                    or not np.allclose(v,(-1. if odd else 1.)*v.swapaxes(1,2),rtol=1.e-9,atol=1.e-10)):
                raise ValueError("Invalid shape, time parity or values in the induced potential")
            actual = v.transpose(2,1,0)[:n,n:].reshape(len(t),-1)
            expected = D@u if odd else 2.*spin*(K@u)
            mismatch = np.linalg.norm(actual-expected,axis=0)
            if np.any(mismatch>1.e-8*np.maximum(1.,np.linalg.norm(expected,axis=0))):
                raise ValueError("Induced potential disagrees with the transition Hessian")
            return v.astype(np.float64,copy=False)

        return cls._localized_response(n,x,t,K,D,induced,xc_cubic,spin,order,edge_ev,min_eta,fingerprint)

    @classmethod
    def _localized_response(cls,n,x,t,K,D,induced,xc_cubic,spin,order,edge_ev,min_eta,fingerprint):
        sqrt = np.sqrt(t)
        drive = x[:,:n,n:].reshape(3,-1).T
        # Casida equation in squared energy, no rotating-wave approximation.
        if D is None:
            a = np.diag(t*t)+2.*spin*(sqrt[:,None]*K*sqrt[None])
        else:
            try:
                R = np.linalg.cholesky(np.diag(t)+D)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Unstable current sector in the stationary electronic reference") from exc
            a = R.T@((np.diag(t)+2.*spin*K)@R)
            a = .5*(a+a.T)
        eig,V = np.linalg.eigh(a)
        if eig[0]<=0.:
            raise ValueError(f"Unstable singlet sector, minimum squared excitation {eig[0]:.12g} eV^2")
        modes = sqrt[:,None]*V if D is None else R@V
        poles,sub = _field_subspace(eig,modes.T@drive,edge_ev,order)
        if sub is not None:
            low,W = sub
            modes = np.concatenate((modes[:,low],modes[:,~low]@W),axis=1)
        op = np.concatenate((x,induced(modes,False)),axis=0)
        derivative=xc_cubic(modes.copy()) if xc_cubic is not None else None
        if xc_cubic is not None and derivative is None:
            raise ValueError("The adiabatic vertex callback did not return a tensor")
        dual = modes/t[:,None]
        mixed = correction = None
        if D is not None:
            # R R^T = T. Use the dual mode T^{-1} M on all three legs.
            dual = np.linalg.solve(R.T,np.linalg.solve(R,modes))
            current = induced(dual,True)
            mixed = _field_project(current,modes,n,odd_modes=dual)
            correction = spin*COULOMB_EV_ANGSTROM*(drive.T@D@drive)[np.triu_indices(3)]
        return cls.from_modes(poles,modes.T@drive,_field_project(op,modes,n),
                              _field_project(op,dual,n),occupancy_weight=spin,fingerprint=fingerprint,
                              min_eta=min_eta,edge_ev=edge_ev,third_vertex=derivative,
                              mixed_vertex=mixed,current_moment=correction,projected=len(poles)<len(eig))

    def verify(self, bare):
        n = len(self.energy)
        if (not n or bare.gap<=_IPA_DEG_EV or self.energy.shape!=(n,) or self.linear.shape!=(n,6)
                or self.nonlinear.shape[1:]!=(2*n,18) or not 1<=len(self.nonlinear)<=5
                or not 0.<self.min_eta<=bare.min_eta*(1.+1.e-12)
                or not self.min_eta<self.edge_ev<float("inf")
                or (self.projected is not None and type(self.projected) is not bool)
                or len(self.fingerprint)!=64 or any(x not in "0123456789abcdef" for x in self.fingerprint)
                or self.schema not in ("direct-rpa-v1","adiabatic-v1","adiabatic-current-v1") or self.energy.min()<=0.
                or (self.schema=="direct-rpa-v1" and self.energy.min()<bare.energy.min()-1.e-7)
                or any(not np.isfinite(x).all() for x in (self.energy,self.linear,self.nonlinear))):
            raise ValueError("Invalid microscopic field archive or incompatible gap")
        _passive_residues(self.linear,"Non-passive screened oscillator")
        # A stable, instantaneous density kernel conserves the leading 1/z^2
        # term in the response of the *same* truncated orbital space.
        first, bare_first = self.energy@self.linear, bare.energy@bare.linear
        if self.schema=="adiabatic-current-v1":
            m = self.current_moment
            if (m is None or m.shape!=(6,) or np.iscomplexobj(m) or not np.isfinite(m).all()):
                raise ValueError("Missing or invalid current moment for this electronic frame")
            bare_first = bare_first+m
        elif self.current_moment is not None:
            raise ValueError("Unexpected current moment for a density-only response")
        if np.linalg.norm(first-bare_first)>1.e-8*max(1.,np.linalg.norm(bare_first)):
            raise ValueError("Microscopic field and independent-particle oscillator sums disagree")
        return self


    def _digest(self, parent):
        h = hashlib.sha256(b"e3mu-response-vertices-v1")
        h.update(f"{parent}:{self.schema}:{float(self.min_eta):.17g}:{float(self.edge_ev):.17g}:{self.fingerprint}".encode())
        self._hash_window(h)
        _hash_optical_arrays(h,(self.energy,self.linear,self.nonlinear,self.current_moment))
        return h.hexdigest()

    def _write(self, group):
        group.attrs.update(schema=self.schema,min_eta=self.min_eta,edge_ev=self.edge_ev,fingerprint=self.fingerprint)
        if self.projected is not None:group.attrs["projected"]=self.projected
        for name in ("energy","linear","nonlinear","current_moment"):
            a = getattr(self,name)
            if a is not None:
                group.create_dataset(name,data=a,compression="gzip",shuffle=True)

    @classmethod
    def _read(cls, group):
        b = group.attrs
        if b.get("schema") not in ("direct-rpa-v1","adiabatic-v1","adiabatic-current-v1"):
            raise ValueError("Unsupported microscopic field archive")
        projected=b.get("projected")
        if projected is not None and not isinstance(projected,(bool,np.bool_)):
            raise ValueError("Invalid microscopic projection flag")
        return cls(group["energy"][:],group["linear"][:],group["nonlinear"][:],float(b["min_eta"]),
                   float(b["edge_ev"]),str(b["fingerprint"]),str(b["schema"]),
                   group["current_moment"][:] if "current_moment" in group else None,
                   None if projected is None else bool(projected))

    def write_velocity(self, node, *, parent_sha256=None):
        """Bind an offline, unsampled response to its velocity operators.

        For corrected inputs supply the final corrected electronic fingerprint.
        Keep the same occupied bundle, spin convention and full reciprocal grid.
        No optical observations or linewidth-dependent amplitudes belong here.
        """
        parent = optical_velocity_fingerprint(node) if parent_sha256 is None else str(parent_sha256)
        if not re.fullmatch("[0-9a-f]{64}",parent):
            raise ValueError("Invalid electronic frame fingerprint")
        digest = self._digest(parent)
        field = node.create_group("response_vertices")
        self._write(field)
        field.attrs.update(parent_sha256=parent,sha256=digest,units="eV,angstrom,extensive")

    @classmethod
    def _from_velocity(cls,node,grid):
        group = node["response_vertices"]
        if (group.attrs.get("units")!="eV,angstrom,extensive"
                or group.attrs.get("parent_sha256")!=grid.fingerprint):
            raise ValueError("The response vertices do not match this electronic frame")
        field = cls._read(group)
        if group.attrs.get("sha256")!=field._digest(grid.fingerprint):
            raise ValueError("Stale or corrupt microscopic response vertices")
        return replace(grid,collective=field).verify()

    @classmethod
    def from_bloch(cls, h, connection, factors, cell, mesh, occupied, *, fingerprint,
                   min_eta=.08*math.exp(-2.), edge_ev=8., order=12, spin=2, time_reversal=None,
                   shifts=(), current_factors=None, density_signs=None, current_signs=None):
        """Matrix-free instantaneous fields on a reciprocal Wannier torus.

        Inputs use orthonormal lattice gauge and odd FFT order from Gamma.
        h[k,n,n] in eV, connection[k,3,n,n] in angstrom (r=i d_k+A),
        separable Hermitian Coulomb factors [naux,k,n,n] in sqrt(eV).
        A mesh axis of one suppresses its derivative. Do not use a symmetry
        path or nonorthogonal AO matrices as Wannier data. For a spinor
        input give the unitary part of time reversal and spin=1.

        Inverse block moments match static response. Additional complex
        shifts in eV can resolve a desired spectral interval. Check convergence
        in k mesh, auxiliary rank, order and shifts before exporting a frame.
        The k derivative acts on *operators*, never eigenvector phases.

        Optional nonlocal current factors in sqrt(eV) are anti-Hermitian,
        reciprocal under the same time reversal. Each acts on a density
        variation as B Tr(B^dagger dP)/nk. Supply one sign (+1 or -1)
        per factor, with magnitudes absorbed in B. Signed factors represent
        a quadratic energy functional. Require stable density AND current
        Hessians. This interface never infers exchange from a band gap.
        """
        h,a,g = (np.asarray(v,np.complex128) for v in (h,connection,factors))
        lattice = np.asarray(cell,np.float64)
        mesh = tuple(mesh)
        currents = np.asarray(current_factors,np.complex128) if current_factors is not None else None
        if (h.ndim!=3 or len(mesh)!=3 or any(not isinstance(j,(int,np.integer)) or j<=0 or j%2!=1 for j in mesh)):
            raise ValueError("Use a full, odd, Gamma-centred tensor grid")
        nk, nb, _ = h.shape
        nv = int(occupied)
        if (nk!=math.prod(mesh) or h.shape!=(nk,nb,nb) or a.shape!=(nk,3,nb,nb)
                or g.ndim!=4 or g.shape[1:]!=h.shape or not 0<nv<nb or nv!=occupied
                or spin not in (1,2) or lattice.shape!=(3,3) or not np.isfinite(lattice).all()
                or (nk>1 and np.linalg.matrix_rank(lattice[np.array(mesh)>1])!=sum(v>1 for v in mesh))
                or not isinstance(order,int) or order<2):
            raise ValueError("Mismatched Bloch field, mesh, order or occupation")
        def signs(values,n):
            if values is None:
                return np.ones(n)
            a = np.asarray(values)
            if a.shape!=(n,) or a.dtype.kind not in "fiu" or not np.all(np.abs(a.astype(float))==1.):
                raise ValueError("Expected one +1 or -1 per response factor")
            return a.astype(float)
        if currents is not None and (currents.ndim!=4 or currents.shape[1:]!=h.shape or not len(currents)):
            raise ValueError("Invalid current factors on this torus")
        se = signs(density_signs,len(g))
        so = signs(current_signs,0 if currents is None else len(currents))
        def dag(x):
            return x.swapaxes(-2,-1).conj()
        u = np.eye(nb) if time_reversal is None else np.asarray(time_reversal,complex)
        if (u.shape!=(nb,nb) or not np.allclose(u@dag(u),np.eye(nb),atol=1.e-10,rtol=1.e-10)
                or min(np.linalg.norm(u@u.conj()+s*np.eye(nb)) for s in (1,-1))>1.e-9):
            raise ValueError("Time reversal must be antiunitary and square to plus or minus one")
        k = np.indices(mesh).reshape(3,-1)
        back = np.ravel_multi_index(tuple(-k),mesh,mode="wrap")
        for blocks in (h,a.swapaxes(0,1),g):
            for start in range(0,len(blocks),8):
                b = blocks[start:start+8]
                if (not np.isfinite(b).all() or not np.allclose(b,dag(b),atol=1.e-9,rtol=1.e-9)):
                    raise ValueError("The Bloch frame and the Coulomb factors must be Hermitian")
            # k is the first index for H and the second for vertices.
            for b in ([blocks] if blocks.ndim==3 else blocks):
                if not np.allclose(b[back],u@b.conj()@dag(u),atol=1.e-9,rtol=1.e-9):
                    raise ValueError("Microscopic field compression requires a reciprocal frame")
        if currents is not None:
            for b in currents:
                if (not np.isfinite(b).all() or not np.allclose(b,-dag(b),atol=1.e-9,rtol=1.e-9)
                        or not np.allclose(b[back],u@b.conj()@dag(u),atol=1.e-9,rtol=1.e-9)):
                    raise ValueError("Current factors must be anti-Hermitian and time-reversal paired")
        e,c = np.linalg.eigh(h)
        v,r = c[:,:,:nv],c[:,:,nv:]
        if e[:,nv].min()-e[:,nv-1].max()<=_IPA_DEG_EV:
            raise ValueError("A disconnected or partially occupied bundle cannot be screened here")
        def coord(b,axis):
            # Discrete i d/dk with exact skew-adjoint differentiation on a torus.
            out = a[:,axis]@b-b@a[:,axis]
            if any(n>1 for n in mesh):
                view = b.reshape(*b.shape[:-3],*mesh,nb,nb)
                for j,n in enumerate(mesh):
                    if n==1 or not lattice[j,axis]:
                        continue
                    ph = n*np.fft.fftfreq(n)
                    ax = view.ndim-5+j
                    p = np.fft.fft(view,axis=ax)*ph.reshape((1,)*ax+(n,)+(1,)*(4-j))
                    out -= lattice[j,axis]*np.fft.ifft(p,axis=ax).reshape(b.shape)
            return out
        def tr(z):
            q = (dag(r)@z@v).reshape(-1,nk*nv*(nb-nv)).T
            return np.vstack((q.real,q.imag))
        size = nk*(nb-nv)*nv
        delta = (e[:,nv:,None]-e[:,None,:nv]).reshape(-1)
        t = np.tile(delta,2)
        weight = spin/nk
        f = -np.concatenate([tr(coord(h,j)) for j in range(3)],axis=1)/np.sqrt(t)[:,None]
        coupling = np.sqrt(2.*weight*t[:,None])*tr(g)
        def metric(A,sign,sector):
            # Diagonalize I+A sign A^T only in the span of A. The
            # orthogonal complement has unit metric, including dark modes.
            q,r1 = np.linalg.qr(A,mode="reduced")
            d = (r1*sign)@r1.T
            s,b = np.linalg.eigh(np.eye(len(d))+.5*(d+d.T))
            if len(s) and s[0]<=0.:
                raise ValueError("Unstable "+sector+" sector of the electronic reference")
            return q@b,s
        if np.any(se<0.):
            metric(coupling/t[:,None],se,"density")
        moment = None
        if currents is not None:
            J = tr(currents)
            F = np.sqrt(2.*weight/t[:,None])*J
            W,s2 = metric(F,so,"current")
            h0 = F.T@f
            moment = (weight*COULOMB_EV_ANGSTROM*((h0.T*so)@h0))[np.triu_indices(3)]
            root,inv = np.sqrt(s2)-1.,1./np.sqrt(s2)-1.
        def transform(z,inverse=False):
            if currents is None:
                return z
            return z+W@((inv if inverse else root)[:,None]*(W.T@z))
        f = transform(f)
        def apply(z):
            y = transform(z)
            return transform((t*t)[:,None]*y+coupling@(se[:,None]*(coupling.T@y)))
        def solve(z,w):
            # T=sqrt(t) Q^2 sqrt(t). After congruence, the only new
            # shifted term is -w^2(Q^-2-I), in the same small span.
            denom = (t*t-w*w)[:,None]
            a1 = transform(z,True)/denom
            factors,coeff = coupling,se
            if currents is not None and w!=0.:
                factors = np.concatenate((coupling,W),axis=1)
                coeff = np.r_[se,-w*w*(1./s2-1.)]
            if len(coeff):
                b1 = factors*coeff/denom
                a1 = a1-b1@np.linalg.solve(np.eye(len(coeff))+factors.T@b1,factors.T@a1)
            return transform(a1,True)
        q = np.empty((len(t),0))
        def extend(y):
            nonlocal q
            scale = np.linalg.norm(y)
            if not scale:
                return y[:,:0]
            for _ in range(2):
                y = y-q@(q.T@y)
            b,s,_ = np.linalg.svd(y,full_matrices=False)
            z = b[:,s>1.e-11*scale]
            q = np.concatenate((q,z),axis=1)
            return z
        y = extend(f)
        for i in range(1,order):
            if not y.shape[1]:
                break
            y = extend(solve(y,0.))
        for sigma in shifts:
            if not np.isfinite(sigma) or complex(sigma).imag<=0.:
                raise ValueError("Use finite retarded shifts in eV")
            z = solve(f,complex(sigma))
            extend(np.concatenate((z.real,z.imag),axis=1))
        if not q.shape[1]:
            raise ValueError("Microscopic projection has no optically active subspace")
        aq = q.T@apply(q)
        poles,L = np.linalg.eigh(.5*(aq+aq.T))
        U = q@L
        even_modes = transform(U)
        induced = np.sqrt(2.*weight)*(even_modes.T@coupling)*se
        width = len(poles)
        # Bound the field scratch across auxiliary channels and k points.
        tile = max(1,(8<<20)//max(1,16*nk*nb*nb))
        def operator(m):
            modes = m[:size]+1j*m[size:]
            return r@modes.T.reshape(-1,nk,nb-nv,nv)@dag(v)
        def vertices(m):
            out = np.zeros((3+width,width,width))
            for first in range(0,width,tile):
                sl = slice(first,min(first+tile,width))
                z = operator(m[:,sl])
                def trace(a1):
                    # Project onto the empty-to-occupied tangent before the real scalar product.
                    return (m.T@tr(a1))
                for j in range(3):
                    out[j,:,sl] = trace(coord(z,j))
                for mu,B in enumerate(g):
                    out[3:,:,sl] += induced[:,mu,None,None]*trace(B@z-z@B)[None]
            return .5*(out+out.swapaxes(1,2))
        R = np.sqrt(t)[:,None]*even_modes
        dual = R/t[:,None] if currents is None else transform(U,True)/np.sqrt(t)[:,None]
        mixed = None
        if currents is not None:
            mixed = np.zeros((width,width,width))
            induced_odd = (2.*weight*(dual.T@J))*so
            for first in range(0,width,tile):
                sl = slice(first,min(first+tile,width))
                z = operator(dual[:,sl])
                for mu,B in enumerate(currents):
                    mixed[:,:,sl] += induced_odd[:,mu,None,None]*(R.T@tr(B@z-z@B))[None]
        result = cls.from_modes(poles,U.T@f,vertices(R),vertices(dual),mixed_vertex=mixed,
                               current_moment=moment,occupancy_weight=weight,fingerprint=fingerprint,
                               min_eta=min_eta,edge_ev=edge_ev,projected=width<len(t))
        if currents is None and np.any(se<0.):
            return replace(result,schema="adiabatic-v1")
        return result
