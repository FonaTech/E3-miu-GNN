

# ══════════════════════════════════════════════════════════════════════════
# SECTION: Unified socket kernel (v6)
# One lattice geometry, one backbone state, and declarative physics sockets.
# Every downstream module reads the same node and edge representations, so a
# new observable adds a socket without a second backbone or a dataset switch.
# ══════════════════════════════════════════════════════════════════════════

SOCKET_ACTIVE = "AUTO_ACTIVE"
SOCKET_OPTIONAL = "OPTIONAL_COMPAT"
SOCKET_UNAVAILABLE = "UNAVAILABLE"
SOCKET_STATES = (SOCKET_ACTIVE, SOCKET_OPTIONAL, SOCKET_UNAVAILABLE)
SOCKET_DOMAIN_LABELS = {0: "molecule", 1: "wire", 2: "sheet", 3: "crystal"}


def _pg_eye(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.eye(3, dtype=dtype, device=device)


def _lattice_frames(cells, flags, xp):
    """Group by active row pattern, never by the material or vacuum height.

    Only the three topology bits are discrete. All projectors and measures
    retain cell derivatives. Never evaluate the unused 3D inverse or normal
    for an isolated point, line, or plane.
    """
    a = _ArrayOps(xp, cells)
    groups = {}
    for i, bits in enumerate(flags):
        groups.setdefault(sum(bits), []).append(i)
    if not groups:
        groups[0] = []
    eye = _pg_eye(cells.dtype, cells.device) if a.torch else xp.eye(3, dtype=cells.dtype)
    pieces = []
    for rank, ids in groups.items():
        same = len(groups) == 1
        uniform = rank in (0,3) or all(flags[i] == flags[ids[0]] for i in ids)
        if uniform:
            c = cells if same else cells[a.index(ids)]
            axes = [k for k,v in enumerate(flags[ids[0]]) if v] if ids else []
        else:
            # Keep the order of the active rows, followed by the unused rows.
            cols = np.argsort(~np.asarray([flags[i] for i in ids],bool), axis=1, kind="stable")
            c = cells[a.index(ids)[:,None], a.index(cols)]
            axes = range(rank)
        zero = xp.zeros_like(c[:,0])
        one = xp.ones_like(c[:,0,0])
        u = v = axis = normal = zero
        length = area = volume = measure = one
        if not axes:
            parallel = xp.zeros_like(c)
        elif len(axes) == 1:
            first = c[:,axes[0]]
            length = volume = measure = a.norm3(first)
            axis = first / length[:,None]
            parallel = axis[:,:,None] * axis[:,None,:]
        elif len(axes) == 2:
            first, second = c[:,axes[0]], c[:,axes[1]]
            cross = a.cross3(first, second)
            measure = area = a.norm3(cross)
            normal = cross / area[:,None]
            u = first / a.norm3(first)[:,None]
            perp = second - a.dot3(second,u)[:,None] * u
            v = perp / a.norm3(perp)[:,None]
            parallel = eye - normal[:,:,None]*normal[:,None,:]
            if a.torch:  # the historical volume field includes the vacuum
                volume = area * xp.abs(a.dot3(c[:,3-sum(axes)],normal))
        else:
            parallel = xp.broadcast_to(eye, c.shape)
            volume = measure = a.floor(xp.abs(a.det3(c)),1.e-8)
            if a.torch:
                area = a.norm3(a.cross3(c[:,0],c[:,1]))
        row = (parallel, u, v, measure)
        pieces.append(row + (axis,normal,length,area,volume) if a.torch else row)
    if len(groups) == 1:
        return pieces[0]
    order = a.index(np.argsort(list(itertools.chain.from_iterable(groups.values()))))
    return tuple(a.concat(col)[order] for col in zip(*pieces))


@dataclass
class PeriodicGeometry:
    """Lattice rank and canonical projectors for one batch of graphs.

    ``dimension`` is the number of periodic directions with a nonzero cell
    vector. The parallel projector spans those directions; the perpendicular
    projector spans the isolated directions. A stress component with any
    perpendicular index is not a physical conjugate variable and is projected
    out before it reaches an observable.
    """

    dimension: torch.Tensor          # (B,) int64
    n_periodic: torch.Tensor         # (B,) int64
    cell: torch.Tensor               # (B, 3, 3) row vectors
    parallel: torch.Tensor           # (B, 3, 3)
    perpendicular: torch.Tensor      # (B, 3, 3)
    volume: torch.Tensor             # (B,) 3D cell volume or 2D slab box volume
    area: torch.Tensor               # (B,) in-plane area, one when undefined
    length: torch.Tensor             # (B,) periodic length, one when undefined
    axis: torch.Tensor               # (B, 3) wire axis, zero otherwise
    normal: torch.Tensor             # (B, 3) sheet normal, zero otherwise
    plane_u: torch.Tensor            # (B, 3) first in-plane basis vector
    plane_v: torch.Tensor            # (B, 3) second in-plane basis vector
    periodic_axes: Optional[torch.Tensor] = None
    free_rotation: Optional[bool] = None

    @classmethod
    def from_batch(cls, batch: Any) -> "PeriodicGeometry":
        n = _batch_num_graphs(batch)
        pos = batch.positions
        raw = getattr(batch, "cell", None)
        if raw is None or not n:
            cell_t = pos.new_zeros((n,3,3))
            active = torch.zeros((n,3), device=pos.device, dtype=torch.bool)
        else:
            cell_t, pbc = _batch_cell_pbc(batch, n)
            cell_t = cell_t.to(pos)
            active = pbc & (torch.linalg.vector_norm(cell_t.detach(),dim=-1)>1.e-8)
        n_periodic = active.sum(-1).to(torch.long)
        # One small transfer of topology bits replaces a separate nonzero
        # synchronization per graph. Wrapped forward-AD tensors have no storage.
        if getattr(torch._C, "_are_functorch_transforms_active", lambda: False)():
            flags = [[bool(x) for x in row] for row in active]
        else:
            flags = active.tolist()
        par, u, v, _, axis, normal, length, area, volume = _lattice_frames(cell_t,flags,torch)
        return cls(dimension=n_periodic, periodic_axes=active, free_rotation=any(sum(f)<2 for f in flags),
                   n_periodic=n_periodic, cell=cell_t, parallel=par, perpendicular=_pg_eye(pos.dtype,pos.device)-par,
                   volume=volume, area=area, length=length, axis=axis, normal=normal, plane_u=u, plane_v=v)

    def astype(self, *, device: torch.device | None = None,
               dtype: torch.dtype | None = None) -> "PeriodicGeometry":
        """Move the geometry to another device or floating-point precision."""
        fields = {}
        for name in ("cell", "parallel", "perpendicular", "volume", "area",
                     "length", "axis", "normal", "plane_u", "plane_v"):
            value = getattr(self, name)
            fields[name] = value.to(device=device, dtype=dtype)
        fields["dimension"] = self.dimension.to(device=device)
        fields["n_periodic"] = self.n_periodic.to(device=device)
        if self.periodic_axes is not None:
            fields["periodic_axes"] = self.periodic_axes.to(device=device)
        return dataclasses.replace(self, **fields)

    def measure(self) -> torch.Tensor:
        """Conjugate measure M_d: 1, L, A, or V for d = 0, 1, 2, 3.

        The elastic tensor is an energy density with respect to this measure;
        a sheet uses its in-plane area rather than the vacuum-padded box.
        """
        dimension = self.dimension
        return torch.where(dimension == 0, torch.ones_like(self.volume),
               torch.where(dimension == 1, self.length,
               torch.where(dimension == 2, self.area, self.volume)))

    def project_stress(self, stress: torch.Tensor) -> torch.Tensor:
        """Return the strain-conjugate block P_parallel sigma P_parallel."""
        return self.parallel @ stress @ self.parallel

    def project_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Project a rank-2 per-graph tensor onto the periodic subspace."""
        return self.parallel @ tensor @ self.parallel

    def is_dimension(self, value: int) -> torch.Tensor:
        return self.dimension == int(value)

    def summary(self) -> Dict[str, torch.Tensor]:
        return {"dimension": self.dimension.detach(), "volume": self.volume.detach(),
                "area": self.area.detach(), "length": self.length.detach()}
