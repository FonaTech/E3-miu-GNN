

class SelfConsistentPolarization(torch.nn.Module):
    """Thole-damped induced dipoles from the exact linear equilibrium solve."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.max_iter = int(cfg.deq_max_iter)
        self.tol = float(cfg.deq_tol)
        self.damping = float(cfg.deq_damping)
        self.alpha_max = float(cfg.deq_alpha_max)
        self.smearing = float(cfg.qeq_smearing)
        self.metric_sigma = self.smearing if cfg.physics_revision >= 3 else None
        self.open_green = _open_green_enabled(cfg)
        self.full_tensor = bool(cfg.scp_tensor)
        self.permanent_interactions = bool(cfg.deq_permanent_interactions)
        self.field_factor = ALPHA_VOLUME_TO_EV_PER_FIELD2 if cfg.polarizability_unit.lower() == "angstrom3" else 1.
        if not math.isfinite(self.damping) or self.damping <= 0.0:
            raise ValueError("deq_damping must be finite and greater than zero")
        if not math.isfinite(self.alpha_max) or self.alpha_max <= 0.0:
            raise ValueError("deq_alpha_max must be finite and greater than zero")

    def _interaction_tensor(
        self,
        pos: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        alpha_volume: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return displacements, damped charge fields, and the Thole dipole tensor."""
        dr, r2, dyad = _torch_pair_moments(pos, cell, pbc, self.metric_sigma, tensor=True)
        atom_count = int(pos.shape[0])
        diagonal = torch.eye(atom_count, dtype=torch.bool, device=pos.device)
        r = torch.sqrt(torch.clamp(r2, min=1e-12))
        raw_inv_r3 = torch.where(
            diagonal,
            torch.zeros_like(r),
            torch.pow(torch.clamp(r2, min=1e-12), -1.5),
        )
        if alpha_volume is None:
            # Compatibility path for callers without learned polarizabilities.
            reference = max(self.smearing**3, 1e-6)
            alpha_volume = torch.full(
                (atom_count,), reference, dtype=pos.dtype, device=pos.device
            )
        alpha_volume = torch.clamp(
            alpha_volume.to(dtype=pos.dtype, device=pos.device),
            min=1e-8,
            max=self.alpha_max,
        )
        # Exponential Thole damping uses the polarizability-scaled separation
        # u_ij = r_ij / (alpha_i alpha_j)^(1/6).  The distinct f3/f5 factors
        # preserve the tensor form while preventing a short-range polarization
        # catastrophe.  ``deq_damping`` is the conventional dimensionless a.
        pair_scale = torch.pow(
            torch.clamp(alpha_volume[:, None] * alpha_volume[None, :], min=1e-16),
            1.0 / 6.0,
        )
        if dyad is None:
            rhat = dr/r.unsqueeze(-1).clamp(min=1.e-12)
            dyad = rhat[..., :,None]*rhat[...,None,:]
        inverse,tensor = _thole_response(r,raw_inv_r3,pair_scale,self.damping,dyad,~diagonal,torch)
        return dr,inverse,tensor

    def _fields(
        self,
        pos: torch.Tensor,
        q: torch.Tensor,
        dipoles: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dr, inv_r3, interaction = self._interaction_tensor(pos, cell, pbc)
        charge_field = COULOMB_EV_ANGSTROM * torch.sum(
            q.view(1, -1, 1) * dr * inv_r3.unsqueeze(-1), dim=1
        )
        dipole_field = torch.einsum("ijab,jb->ia", interaction, dipoles)
        return charge_field, dipole_field

    def forward(
        self,
        *,
        atomic_alpha: torch.Tensor,
        charges: torch.Tensor,
        permanent_dipoles: torch.Tensor,
        batch: Any,
        field: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        num_graphs = _batch_num_graphs(batch)
        induced = torch.zeros_like(batch.positions)
        energies: List[torch.Tensor] = []
        residuals: List[torch.Tensor] = []
        iterations: List[torch.Tensor] = []
        stability_shifts: List[torch.Tensor] = []
        for graph_index in range(num_graphs):
            mask = batch.batch == graph_index
            pos = batch.positions[mask]
            q = charges[mask]
            p0 = permanent_dipoles[mask]
            atomic = atomic_alpha[mask]
            if getattr(self, "full_tensor", False):
                factor, alpha_volume = _scp_atomic_factor(atomic, self.alpha_max, self.field_factor, torch)
            else:
                alpha_volume = torch.diagonal(atomic, dim1=-2, dim2=-1).mean(dim=-1)
                alpha_volume = alpha_volume * (self.field_factor / ALPHA_VOLUME_TO_EV_PER_FIELD2)
                alpha = torch.clamp(alpha_volume * ALPHA_VOLUME_TO_EV_PER_FIELD2,
                                    min=1e-8, max=self.alpha_max * ALPHA_VOLUME_TO_EV_PER_FIELD2)
                factor = torch.diag_embed(torch.sqrt(alpha)[:, None].expand(-1, 3))
            cell, pbc = _graph_cell_pbc(batch, graph_index, num_graphs)
            use_periodic = self.open_green and bool(pbc.any().detach().cpu())
            if use_periodic:
                z = getattr(batch,"atomic_numbers",None)
                charge_field,interaction = _torch_open_green(pos,cell,pbc,None if z is None else z.reshape(-1)[mask],
                                                              factor=factor,charges=q)
            else:
                dr, inv_r3, interaction = self._interaction_tensor(
                    pos, cell, pbc, alpha_volume=alpha_volume
                )
                charge_field = COULOMB_EV_ANGSTROM * torch.sum(
                    q.view(1, -1, 1) * dr * inv_r3.unsqueeze(-1), dim=1
                )
            permanent_field = torch.einsum("ijab,jb->ia", interaction, p0)
            driving = (
                field[graph_index].view(1, 3)
                + charge_field
                + permanent_field
            )

            # The fixed-point equation is linear. Solving its symmetric form
            # directly is both more accurate and much more memory efficient
            # than retaining up to 50 unrolled iterations for force training.
            scaled_interaction = torch.einsum("iac,ijab,jbd->ijcd", factor, interaction, factor)
            atom_count = int(pos.shape[0])
            matrix_size = 3 * atom_count
            interaction_matrix = scaled_interaction.permute(0, 2, 1, 3).reshape(
                matrix_size, matrix_size
            )
            identity = torch.eye(
                matrix_size, dtype=pos.dtype, device=pos.device
            )
            hessian = identity - 0.5 * (
                interaction_matrix + interaction_matrix.transpose(0, 1)
            )
            # A 1e-5 floor permits a 1e5 response amplification and is not a
            # meaningful equilibrium for a learned polarizable model.  Keep the
            # scaled Hessian safely positive while retaining an exact solve.
            stability_floor = 5.e-2
            stability_shift = pos.new_zeros(()) if use_periodic else _smooth_stability_shift(
                hessian, torch.ones_like(torch.diagonal(hessian)), stability_floor, torch
            )
            stable_hessian = hessian + stability_shift * identity
            rhs = torch.einsum("iac,ia->ic", factor, driving).reshape(-1)
            cholesky = torch.linalg.cholesky(stable_hessian)
            intermediate = torch.linalg.solve_triangular(
                cholesky, rhs.unsqueeze(-1), upper=False
            )
            transformed = torch.linalg.solve_triangular(
                cholesky.transpose(0, 1), intermediate, upper=True
            ).squeeze(-1)
            p = torch.einsum("iac,ic->ia", factor, transformed.reshape(atom_count, 3))
            residual = torch.max(
                torch.abs(stable_hessian @ transformed - rhs)
            )
            energy = (
                0.5 * transformed @ stable_hessian @ transformed
                - transformed @ rhs
            )
            if getattr(self, "permanent_interactions", False):
                # p0 dot E_q counts each charge-dipole pair once. The dipole
                # field contains both orientations of each dipole pair.
                energy = energy - torch.sum(p0 * (charge_field + .5 * permanent_field))
            induced[mask] = p
            energies.append(energy)
            residuals.append(residual)
            iterations.append(
                torch.ones((), dtype=pos.dtype, device=pos.device)
            )
            stability_shifts.append(stability_shift)
        return {
            "induced_dipoles": induced,
            "energy": torch.stack(energies),
            "residual": torch.stack(residuals),
            "iterations": torch.stack(iterations),
            "stability_shift": torch.stack(stability_shifts),
        }


# Periodic D4(BJ) numerical fallback. Derived from tad-dftd4 0.8.0 (D4Model,
# EEQ tables, trapzd) and tad-mctc 0.7.0 (Pauling), Apache-2.0. The payload
# is only a little-endian FP64 array, never executable code or a pickle.
# Z=1..103, one row per element: five scalars, seven reference multiplicities,
# CN, charge, 7x23 imaginary polarizabilities. Then 23 quadrature weights.
# Embedded tables keep both distributions usable on periodic-only nodes.
_D4_TABLE_DIGEST = "06bb802d2649bf03169522a23afbd5f1cc2cb9cde6c0d3f6315ab5643b7f45e1"
_D4_BJ_DEFAULTS = {'pbe': {'s8': 0.95948085, 'a1': 0.38574991, 'a2': 4.80688534}, 'pbe0': {'s8': 1.20065498, 'a1': 0.40085597, 'a2': 5.02928789}, 'b3lyp': {'s8': 2.02929367, 'a1': 0.40868035, 'a2': 4.53807137}}
