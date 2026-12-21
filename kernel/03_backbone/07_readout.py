

def _l1_core(z_table, cfg):
    kwargs = dict(num_elements=len(z_table), hidden=int(cfg.num_channels),
                  num_layers=int(cfg.num_interactions), rbf_dim=int(cfg.num_radial_basis),
                  r_max=float(cfg.r_max))
    if cfg.e3mu_use_l3 and not cfg.e3mu_use_parity:
        cfg.e3mu_use_parity = True
    if cfg.e3mu_use_parity:
        return FastEquivariantCoreO3(type_zs=list(getattr(z_table, "zs", ())), cfg=cfg, **kwargs)
    return FastEquivariantCore(**kwargs, smooth_neighbors=cfg.physics_revision >= 2, cutoff_c2=cfg.cutoff_c2)


def _l1_mlp(hidden, output):
    return torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
                               torch.nn.Linear(hidden, output))


# The head registry owns the tensor shapes and checkpoint names. A new
# observable can supply a Torch/MLX readout using this feature contract.
@dataclass(frozen=True)
class _L1AuxiliaryReadout:
    module: str
    channels: int
    evaluate: Callable[..., Any]


def _l1_binding_readout(weight, _features, _basis, _eye, sum_atoms, area, _array):
    return sum_atoms(weight[:, 0]) / area


def _l1_elastic_readout(weight, features, basis, eye, sum_atoms, area, array):
    """Direct relaxed-ion tangent with both minor and major symmetries."""
    t = array.mean(array.einsum("nak,kij->naij", features["t2"], basis), axis=1)
    terms = (array.einsum("ij,kl->ijkl", eye, eye),
             array.einsum("ik,jl->ijkl", eye, eye) + array.einsum("il,jk->ijkl", eye, eye),
             array.einsum("ij,nkl->nijkl", eye, t) + array.einsum("nij,kl->nijkl", t, eye),
             array.einsum("nij,nkl->nijkl", t, t))
    atom = sum(weight[:, index, None, None, None, None] * term
               for index, term in enumerate(terms))
    return sum_atoms(atom) * (_L1_EV_PER_ANGSTROM2_TO_N_PER_M / area)[:, None, None, None, None]


def _l1_rank4_elasticity(weight, unit, cutoff, sum_edges, sum_atoms, area, eye, array):
    mass = sum_edges(cutoff)
    u2 = sum_edges(array.einsum("ei,ej,e->eij", unit, unit, cutoff))
    u4 = sum_edges(array.einsum("ei,ej,ek,el,e->eijkl", unit, unit, unit, unit, cutoff))
    trace2 = (array.einsum("ij,nkl->nijkl", eye, u2)
              + array.einsum("ik,njl->nijkl", eye, u2)
              + array.einsum("il,njk->nijkl", eye, u2)
              + array.einsum("jk,nil->nijkl", eye, u2)
              + array.einsum("jl,nik->nijkl", eye, u2)
              + array.einsum("kl,nij->nijkl", eye, u2))
    trace0 = (array.einsum("ij,kl->ijkl", eye, eye)
              + array.einsum("ik,jl->ijkl", eye, eye)
              + array.einsum("il,jk->ijkl", eye, eye))
    harmonic = u4 - trace2 / 7. + trace0 * mass[:, None, None, None, None] / 35.
    amplitude = weight.reshape(-1) / array.sqrt(1. + mass * mass)
    total = sum_atoms(harmonic * amplitude[:, None, None, None, None])
    return total * (_L1_EV_PER_ANGSTROM2_TO_N_PER_M / area)[:, None, None, None, None]


_L1_EV_PER_ANGSTROM2_TO_N_PER_M = 16.02176634  # exact SI conversion
_L1_AUXILIARY_READOUTS = {
    "binding_energy_areal": _L1AuxiliaryReadout("binding_head", 1, _l1_binding_readout),
    "stiffness_sheet": _L1AuxiliaryReadout("elastic_head", 4, _l1_elastic_readout),
}


def _l1_charge_descriptor(batch):
    num_graphs = (int(batch.ptr.numel() - 1) if hasattr(batch, "ptr") and batch.ptr is not None
                  else int(getattr(batch, "num_graphs", 1)))
    dtype = (batch.positions.dtype if hasattr(batch, "positions") and torch.is_tensor(batch.positions)
             else torch.get_default_dtype())
    total_charge = _batch_total_charge(batch, num_graphs, dtype)
    counts = (torch.diff(batch.ptr).to(dtype).clamp_min(1.0)
              if hasattr(batch, "ptr") and batch.ptr is not None
              else torch.ones_like(total_charge))
    charge = total_charge.reshape(-1) / counts
    # Missing charge defaults to the neutral state. Keep two channels for
    # released checkpoints; the offset channel cannot depend on supervision.
    return torch.stack((charge, torch.ones_like(charge)), dim=-1)
