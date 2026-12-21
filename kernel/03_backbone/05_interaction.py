

class FastEquivariantBlockO3(torch.nn.Module):
    """
    Equivariant message passing with distinct polar and axial vectors.

    A cross product of two polar vectors produces an axial vector.
    Under inversion an axial vector (1e) retains its sign. A polar vector
    (1o) changes sign. Mixing the two can produce spurious dipoles in
    centrosymmetric structures.

    Channels:
      s   : (n, H)      scalar       [0e]  — invariant
      v   : (n, H, 3)   polar vec    [1o]  — true vectors, e.g. forces/dipoles
      a   : (n, H, 3)   axial vec    [1e]  — pseudo-vectors, cross products live here
      t2  : (n, H, 5)   ST rank-2    [2e]  — symmetric traceless quadrupole
      t3  : (n, H, 7)   ST rank-3    [3o]  — optional octupole channel
    """

    def __init__(self, hidden: int, rbf_dim: int, *, use_l3: bool, smooth_neighbors: bool = True):
        super().__init__()
        self.hidden = int(hidden)
        self.smooth_neighbors = smooth_neighbors
        self.use_l3 = bool(use_l3)
        self.register_buffer("st_basis", _build_st_basis(torch.get_default_dtype()), persistent=False)
        if self.use_l3:
            self.register_buffer("st3_basis", _build_st3_basis(torch.get_default_dtype()), persistent=False)
        else:
            self.register_buffer("st3_basis", torch.zeros((7, 3, 3, 3), dtype=torch.get_default_dtype()), persistent=False)

        # Number of filter weight chunks:
        #   Without L=3: 12 (3 scalar + 4 polar-v + 2 axial-a + 3 tensor-t2)
        #   With    L=3: 18 (+1 scalar-from-t3, +1 polar-from-t3, +1 t2-from-t3, +3 t3-updates)
        n_chunks = 18 if self.use_l3 else 12
        self._n_chunks = int(n_chunks)
        self.filter = torch.nn.Sequential(
            torch.nn.Linear(rbf_dim, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, self._n_chunks * hidden),
        )

        # Update MLP uses only parity-even invariants (norms) to preserve rotation and reflection symmetry.
        # Inputs: s, agg_s, ||v||^2, ||a||^2, ||t2||^2, (||t3||^2 if use_l3)
        # Outputs: ds, gate_v, gate_a, gate_t2, gate_self_a, (gate_t3 if use_l3)
        in_mult = 6 if self.use_l3 else 5
        out_mult = 6 if self.use_l3 else 5
        self.update = torch.nn.Sequential(
            torch.nn.Linear(in_mult * hidden, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, out_mult * hidden),
        )

        # Self-coupling: (v x v) -> axial (1e). Updates 'a', NOT 'v'.
        self.self_v_a = torch.nn.Linear(hidden, hidden, bias=False)
        self.self_v_b = torch.nn.Linear(hidden, hidden, bias=False)

        # Separate gated nonlinearities for t2 and t3.
        self.t2_act_s = torch.nn.Linear(hidden, hidden)
        self.t2_act_norm = torch.nn.Linear(hidden, hidden)
        self.t3_act_s = torch.nn.Linear(hidden, hidden)
        self.t3_act_norm = torch.nn.Linear(hidden, hidden)
        self.norm = torch.nn.LayerNorm(hidden)

    def forward(
        self,
        bloch_transfer: Optional[torch.Tensor] = None,
        *,
        s: torch.Tensor,        # (n_nodes, H)
        v: torch.Tensor,        # (n_nodes, H, 3) polar
        a: torch.Tensor,        # (n_nodes, H, 3) axial
        t2: torch.Tensor,       # (n_nodes, H, 5)
        t3: torch.Tensor,       # (n_nodes, H, 7) — ignored when use_l3=False
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        r: torch.Tensor,
        rbf: torch.Tensor,
        cutoff: torch.Tensor,
        num_nodes: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._messages(s, v, a, t2, t3, edge_index, edge_vec, r, rbf, cutoff, num_nodes, bloch_transfer)

    def _messages(self, s: torch.Tensor, v: torch.Tensor, a: torch.Tensor, t2: torch.Tensor, t3: torch.Tensor,
                  edge_index: torch.Tensor, edge_vec: torch.Tensor, r: torch.Tensor,
                  rbf: torch.Tensor, cutoff: torch.Tensor, num_nodes: int,
                  bloch_transfer: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        src = edge_index[0]
        dst = edge_index[1]

        s_j = s[dst]
        v_j = v[dst]
        a_j = a[dst]
        t2_j = t2[dst]
        t3_j = t3[dst]
        if not torch.jit.is_scripting() and bloch_transfer is not None:
            s_j, v_j, a_j, t2_j = (_bloch_neighbour(x, bloch_transfer) for x in (s_j, v_j, a_j, t2_j))
            if self.use_l3:
                t3_j = _bloch_neighbour(t3_j, bloch_transfer)

        w = self.filter(rbf) * cutoff.unsqueeze(-1)
        chunks = _core_chunks(w, self._n_chunks)
        zero_chunk = torch.zeros_like(chunks[0])

        # --- Scalar (0e) weight chunks ---
        w_ss = chunks[0]    # s_j -> scalar
        w_sd = chunks[1]    # v_j . u -> scalar (1o x 1o -> 0e dot product)
        w_sq2 = chunks[2]   # t2:(u x u) -> scalar
        w_sq3 = zero_chunk
        off = 3
        if self.use_l3:
            w_sq3 = chunks[3]   # t3:(u x u x u) -> scalar
            off = 4

        # --- Polar vector (1o) weight chunks ---
        w_vv = chunks[off + 0]   # v_j -> polar
        w_vs = chunks[off + 1]   # s_j * u -> polar
        w_vt = chunks[off + 2]   # t2 . u -> polar (2e x 1o -> 1o)
        w_va = chunks[off + 3]   # a x u -> polar (1e x 1o -> 1o)
        w_v3 = zero_chunk
        off2 = off + 4
        if self.use_l3:
            w_v3 = chunks[off2]  # t3:(u x u) -> polar (3o contracted -> 1o)
            off2 += 1

        # --- Axial vector (1e) weight chunks ---
        w_aa = chunks[off2 + 0]  # a_j -> axial
        w_av = chunks[off2 + 1]  # v x u -> axial (1o x 1o -> 1e cross product)
        off3 = off2 + 2

        # --- ST2 tensor (2e) weight chunks ---
        w_t2t = chunks[off3 + 0]  # t2_j -> tensor
        w_t2u = chunks[off3 + 1]  # s_j * ST(u x u) -> tensor
        w_t2v = chunks[off3 + 2]  # ST(v x u) -> tensor (1o x 1o -> 2e)
        w_t2_3u = zero_chunk
        off4 = off3 + 3
        if self.use_l3:
            w_t2_3u = chunks[off4]  # t3 x u -> 2e
            off4 += 1

        # --- ST3 tensor (3o) weight chunks (use_l3 only) ---
        w_t3t = zero_chunk
        w_t3u3 = zero_chunk
        w_t3t2u = zero_chunk
        if self.use_l3:
            w_t3t = chunks[off4 + 0]    # t3_j -> t3
            w_t3u3 = chunks[off4 + 1]   # s_j * ST3(u x u x u) -> t3
            w_t3t2u = chunks[off4 + 2]  # t2 x u -> 3o (2e x 1o -> 3o)

        u = edge_vec / (r.unsqueeze(-1) + 1e-12)
        u_exp = u[:, None, :].expand_as(v_j)

        # --- Precompute geometry tensors ---
        uu_l2 = torch.einsum("ec,kcd,ed->ek", u, self.st_basis, u)         # (n_edges,5)
        uuu_l3 = torch.zeros((u.shape[0], 7), dtype=u.dtype, device=u.device)
        if self.use_l3:
            uuu_l3 = torch.einsum("ea,mabc,eb,ec->em", u, self.st3_basis, u, u)  # (n_edges,7)

        # --- Scalar messages ---
        dot_vu = torch.einsum("ehc,ec->eh", v_j, u)
        quad_t2 = torch.einsum("ehk,ek->eh", t2_j, uu_l2)
        msg_s = w_ss * s_j + w_sd * dot_vu + w_sq2 * quad_t2
        if self.use_l3:
            quad_t3 = torch.einsum("ehm,em->eh", t3_j, uuu_l3)
            msg_s = msg_s + w_sq3 * quad_t3

        # --- Polar vector messages (1o only — no cross products here!) ---
        t2_u = torch.einsum("ehk,kcd,ed->ehc", t2_j, self.st_basis, u)
        cross_au = torch.cross(a_j, u_exp, dim=-1)   # 1e x 1o -> 1o (correct!)
        msg_v = (
            w_vv.unsqueeze(-1) * v_j
            + (w_vs * s_j).unsqueeze(-1) * u[:, None, :]
            + w_vt.unsqueeze(-1) * t2_u
            + w_va.unsqueeze(-1) * cross_au
        )
        if self.use_l3:
            t3_uu = torch.einsum("ehm,mabc,eb,ec->eha", t3_j, self.st3_basis, u, u)
            msg_v = msg_v + w_v3.unsqueeze(-1) * t3_uu

        # --- Axial vector messages (1e only — cross products go here!) ---
        cross_vu = torch.cross(v_j, u_exp, dim=-1)   # 1o x 1o -> 1e (correct!)
        msg_a = w_aa.unsqueeze(-1) * a_j + w_av.unsqueeze(-1) * cross_vu

        # --- ST2 tensor messages ---
        vu_l2 = torch.einsum("ehc,ed,kcd->ehk", v_j, u, self.st_basis)
        msg_t2 = (
            w_t2t.unsqueeze(-1) * t2_j
            + (w_t2u * s_j).unsqueeze(-1) * uu_l2[:, None, :]
            + w_t2v.unsqueeze(-1) * vu_l2
        )
        if self.use_l3:
            t3_u_mat = torch.einsum("ehm,mabc,ec->ehab", t3_j, self.st3_basis, u)
            t3_u_l2 = torch.einsum("ehab,kab->ehk", t3_u_mat, self.st_basis)
            msg_t2 = msg_t2 + w_t2_3u.unsqueeze(-1) * t3_u_l2

        # --- ST3 tensor messages ---
        msg_t3 = t3_j
        if self.use_l3:
            t2u_l3 = torch.einsum("ehk,kab,ec,mabc->ehm", t2_j, self.st_basis, u, self.st3_basis)
            msg_t3 = (
                w_t3t.unsqueeze(-1) * t3_j
                + (w_t3u3 * s_j).unsqueeze(-1) * uuu_l3[:, None, :]
                + w_t3t2u.unsqueeze(-1) * t2u_l3
            )

        # --- Aggregation ---
        neighbor_mass = torch.jit.annotate(Optional[torch.Tensor], None)
        if getattr(self, "smooth_neighbors", False):
            mass = scatter_sum(cutoff, src, dim_size=num_nodes)
            neighbor_mass = torch.sqrt(1.0 + mass.square())
        agg_s = _equivariant_neighbor_average(msg_s, src, num_nodes, neighbor_mass)
        agg_v = _equivariant_neighbor_average(msg_v, src, num_nodes, neighbor_mass)
        agg_a = _equivariant_neighbor_average(msg_a, src, num_nodes, neighbor_mass)
        agg_t2 = _equivariant_neighbor_average(msg_t2, src, num_nodes, neighbor_mass)
        agg_t3 = _equivariant_neighbor_average(msg_t3, src, num_nodes, neighbor_mass)

        return self.update_sites(s, v, a, t2, t3, agg_s, agg_v, agg_a, agg_t2, agg_t3)

    def update_sites(self, s: torch.Tensor, v: torch.Tensor, a: torch.Tensor,
                     t2: torch.Tensor, t3: torch.Tensor, agg_s: torch.Tensor, agg_v: torch.Tensor,
                     agg_a: torch.Tensor, agg_t2: torch.Tensor, agg_t3: torch.Tensor
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # --- Update gate (uses only even-parity invariants) ---
        v2 = torch.sum(v * v, dim=-1)
        a2 = torch.sum(a * a, dim=-1)
        t2n = torch.sum(t2 * t2, dim=-1)
        if self.use_l3:
            t3n = torch.sum(t3 * t3, dim=-1)
            x = torch.cat([s, agg_s, v2, a2, t2n, t3n], dim=-1)
            ds, gate_v, gate_a, gate_t2, gate_self_a, gate_t3 = _core_chunks(self.update(x), 6)
        else:
            x = torch.cat([s, agg_s, v2, a2, t2n], dim=-1)
            ds, gate_v, gate_a, gate_t2, gate_self_a = _core_chunks(self.update(x), 5)
            gate_t3 = torch.zeros_like(gate_v)

        s_new = self.norm(s + ds)

        # Self axial boost: v x v -> axial (1e). Updates 'a', NOT 'v'.
        vt = v.permute(0, 2, 1)
        aa_self = self.self_v_a(vt).permute(0, 2, 1)
        bb_self = self.self_v_b(vt).permute(0, 2, 1)
        self_ax = torch.cross(aa_self, bb_self, dim=-1)  # (n_nodes, H, 3) axial

        v_new = _smooth_equivariant_bound(
            v + _smooth_scalar_bound(gate_v).unsqueeze(-1) * agg_v
        )
        a_new = _smooth_equivariant_bound(
            a
            + _smooth_scalar_bound(gate_a).unsqueeze(-1) * agg_a
            + _smooth_scalar_bound(gate_self_a).unsqueeze(-1) * self_ax
        )
        t2_new = _smooth_equivariant_bound(
            t2 + _smooth_scalar_bound(gate_t2).unsqueeze(-1) * agg_t2
        )
        t3_new = _smooth_equivariant_bound(
            t3 + _smooth_scalar_bound(gate_t3).unsqueeze(-1) * agg_t3
        )

        t2_norm = torch.sqrt(torch.sum(t2_new * t2_new, dim=-1) + 1e-12)
        t2_gate = _smooth_scalar_bound(
            torch.nn.functional.silu(self.t2_act_s(s_new) + self.t2_act_norm(t2_norm))
        )
        t2_new = _smooth_equivariant_bound(t2_new * t2_gate.unsqueeze(-1))

        if self.use_l3:
            t3_norm = torch.sqrt(torch.sum(t3_new * t3_new, dim=-1) + 1e-12)
            t3_gate = _smooth_scalar_bound(
                torch.nn.functional.silu(self.t3_act_s(s_new) + self.t3_act_norm(t3_norm))
            )
            t3_new = _smooth_equivariant_bound(t3_new * t3_gate.unsqueeze(-1))
        else:
            t3_new = torch.zeros_like(t3_new)

        return s_new, v_new, a_new, t2_new, t3_new


def _eager_cpu_norm(v):
    """Only eager CPU execution can branch on support without a device fence."""
    return (v.device.type == "cpu" and not torch.jit.is_tracing()
            and not getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)()
            and not getattr(torch._C, "_are_functorch_transforms_active", lambda: False)())


def _torch_bond_norm(v: torch.Tensor) -> torch.Tensor:
    """Exact nonzero norm and a finite extension on masked zero edges.

    A clamp *after* vector_norm does not protect its backward-of-backward
    at zero. Never take that derivative on an absent bond. No distance
    floor is added here, each caller retains its own physical threshold.
    """
    if not torch.jit.is_scripting():
        if _eager_cpu_norm(v):
            # Preserve the original backward reduction order for positive
            # bond lengths, including stress and mixed phonon derivatives.
            raw = torch.linalg.vector_norm(v, dim=-1)
            if not bool((raw.detach() == 0.).any()):
                return raw
    # Keep a static graph for device, transform, export and empty-edge paths.
    # Check support at working precision, including underflowed squared norms.
    present = torch.sum(v.detach() * v.detach(), dim=-1) != 0.
    safe = torch.where(present.unsqueeze(-1), v, 1.)
    return torch.where(present, torch.linalg.vector_norm(safe, dim=-1), 0.)
