

class FastEquivariantBlock(torch.nn.Module):
    r"""
    Core equivariant message passing block.
    Implements Formula 5 :
    m_ij = W * (h_j \ times Y(\hat{r}_ij))

    This scalar-vector coupled mechanism efficiently extracts high-order geometric
    features, allowing both invariant (scalar) and equivariant (vector/tensor)
    outputs .
    """
    def __init__(self, hidden: int, rbf_dim: int, *, smooth_neighbors: bool = True):
        super().__init__()
        self.hidden = int(hidden)
        self.smooth_neighbors = smooth_neighbors
        self.register_buffer("st_basis", _build_st_basis(torch.get_default_dtype()), persistent=False)
        self.filter = torch.nn.Sequential(
            torch.nn.Linear(rbf_dim, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, 10 * hidden),
        )
        self.update = torch.nn.Sequential(
            torch.nn.Linear(4 * hidden, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, 4 * hidden),
        )
        self.self_v_a = torch.nn.Linear(hidden, hidden, bias=False)
        self.self_v_b = torch.nn.Linear(hidden, hidden, bias=False)
        self.t_act_s = torch.nn.Linear(hidden, hidden)
        self.t_act_norm = torch.nn.Linear(hidden, hidden)
        self.norm = torch.nn.LayerNorm(hidden)

    def forward(
        self,
        bloch_transfer: Optional[torch.Tensor] = None,
        *,
        s: torch.Tensor,
        v: torch.Tensor,
        t: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        r: torch.Tensor,
        rbf: torch.Tensor,
        cutoff: torch.Tensor,
        num_nodes: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._messages(s, v, t, edge_index, edge_vec, r, rbf, cutoff, num_nodes, bloch_transfer)

    def _messages(self, s: torch.Tensor, v: torch.Tensor, t: torch.Tensor,
                  edge_index: torch.Tensor, edge_vec: torch.Tensor, r: torch.Tensor,
                  rbf: torch.Tensor, cutoff: torch.Tensor, num_nodes: int,
                  bloch_transfer: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        s_j, v_j, t_j = s[dst], v[dst], t[dst]
        if not torch.jit.is_scripting() and bloch_transfer is not None:
            s_j, v_j, t_j = (_bloch_neighbour(x, bloch_transfer) for x in (s_j, v_j, t_j))
        w = self.filter(rbf) * cutoff.unsqueeze(-1)
        w_ss, w_sd, w_sq, w_vv, w_vs, w_vc, w_vt, w_tt, w_tu, w_tv = _core_chunks(w, 10)

        u = edge_vec / (r.unsqueeze(-1) + 1e-12)
        dot_vu = torch.einsum("ehc,ec->eh", v_j, u)
        uu_l2 = torch.einsum("ec,kcd,ed->ek", u, self.st_basis, u)
        quad_t = torch.einsum("ehk,ek->eh", t_j, uu_l2)
        msg_s = w_ss * s_j + w_sd * dot_vu + w_sq * quad_t

        u_exp = u[:, None, :].expand_as(v_j)
        cross_vu = torch.cross(v_j, u_exp, dim=-1)
        t_u = torch.einsum("ehk,kcd,ed->ehc", t_j, self.st_basis, u)
        msg_v = w_vv.unsqueeze(-1)*v_j + (w_vs*s_j).unsqueeze(-1)*u[:,None,:] + w_vc.unsqueeze(-1)*cross_vu + w_vt.unsqueeze(-1)*t_u

        vu_l2 = torch.einsum("ehc,ed,kcd->ehk", v_j, u, self.st_basis)
        msg_t = w_tt.unsqueeze(-1)*t_j + (w_tu*s_j).unsqueeze(-1)*uu_l2[:,None,:] + w_tv.unsqueeze(-1)*vu_l2

        neighbor_mass = torch.jit.annotate(Optional[torch.Tensor], None)
        if getattr(self, "smooth_neighbors", False):
            mass = scatter_sum(cutoff, src, dim_size=num_nodes)
            neighbor_mass = torch.sqrt(1.0 + mass.square())
        agg_s = _equivariant_neighbor_average(msg_s, src, num_nodes, neighbor_mass)
        agg_v = _equivariant_neighbor_average(msg_v, src, num_nodes, neighbor_mass)
        agg_t = _equivariant_neighbor_average(msg_t, src, num_nodes, neighbor_mass)

        v2 = torch.sum(v * v, dim=-1)
        t2 = torch.sum(t * t, dim=-1)
        x = torch.cat([s, agg_s, v2, t2], dim=-1)
        ds, gate_v, gate_t, gate_self = _core_chunks(self.update(x), 4)
        s_new = self.norm(s + ds)

        vt = v.permute(0, 2, 1)
        a = self.self_v_a(vt).permute(0, 2, 1)
        b = self.self_v_b(vt).permute(0, 2, 1)
        self_vec = torch.cross(a, b, dim=-1)

        v_new = _smooth_equivariant_bound(
            v
            + _smooth_scalar_bound(gate_v).unsqueeze(-1) * agg_v
            + _smooth_scalar_bound(gate_self).unsqueeze(-1) * self_vec
        )
        t_new = _smooth_equivariant_bound(
            t + _smooth_scalar_bound(gate_t).unsqueeze(-1) * agg_t
        )
        t_norm = torch.sqrt(torch.sum(t_new * t_new, dim=-1) + 1e-12)
        t_gate = _smooth_scalar_bound(
            torch.nn.functional.silu(self.t_act_s(s_new) + self.t_act_norm(t_norm))
        )
        t_new = _smooth_equivariant_bound(t_new * t_gate.unsqueeze(-1))
        return s_new, v_new, t_new
