

class CosineCutoff(torch.nn.Module):
    """Smooth cosine radial cutoff envelope vanishing at ``r_max``."""
    def __init__(self, r_max: float):
        super().__init__()
        self.r_max = float(r_max)
    def forward(self, r: torch.Tensor) -> torch.Tensor:
        x = r / max(1e-12, self.r_max)
        out = 0.5 * (torch.cos(math.pi * x) + 1.0)
        return out * (x < 1.0).to(out.dtype)

def _c2_cutoff_unit(x):
    """Quintic cutoff on [0,1], factored for precision near the boundary."""
    return (1. - x) ** 3 * (1. + 3. * x + 6. * x ** 2)


class PolynomialCutoff(torch.nn.Module):
    """C^2-continuous polynomial radial cutoff envelope vanishing at ``r_max``."""
    def __init__(self, r_max: float):
        super().__init__()
        self.r_max = float(r_max)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return _c2_cutoff_unit(torch.clamp(r / max(1e-12, self.r_max), min=0., max=1.))


class GaussianRBF(torch.nn.Module):
    """Equally spaced Gaussian radial basis functions over ``[0, r_max]``."""
    def __init__(self, num_basis: int, r_max: float):
        super().__init__()
        self.num_basis = int(num_basis)
        self.r_max = float(r_max)
        centers = torch.linspace(0.0, self.r_max, steps=self.num_basis)
        gamma = float(self.num_basis) / max(1e-12, self.r_max) ** 2
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", torch.tensor(gamma))
    def forward(self, r: torch.Tensor) -> torch.Tensor:
        diff = r.unsqueeze(-1) - self.centers.unsqueeze(0)
        return torch.exp(-self.gamma * diff * diff)


def _smooth_positive_distance(value: torch.Tensor, width: float) -> torch.Tensor:
    # Rationalized (v + sqrt(v^2 + w^2))/2 retains its negative tail in FP32.
    magnitude = abs(value)
    return .5 * (value + magnitude) + .5 * width**2 / ((value * value + width**2)**.5 + magnitude)


def _gaussian_centers(raw: torch.Tensor, r_max: float, count: int) -> torch.Tensor:
    # Parameters retain length units. Across each boundary the response rolls
    # off over 5% of one basis spacing, with algebraic (trainable) tails.
    width = .05 * r_max / max(count - 1, 1)
    left = _smooth_positive_distance(raw, width)
    right = _smooth_positive_distance(r_max - raw, width)
    return r_max * left / (left + right)


class TrainableGaussianRBF(torch.nn.Module):
    """
    Gaussian RBF with learnable centers and widths.

    When bond-length distributions are highly non-uniform, the model can "focus" basis
    functions on chemically relevant distance ranges, improving radial expressiveness.
    """

    def __init__(self, num_basis: int, r_max: float):
        super().__init__()
        if num_basis < 1:
            raise ValueError("num_basis must be >= 1")
        self.num_basis = int(num_basis)
        self.r_max = float(r_max)
        centers0 = torch.linspace(0.0, self.r_max, steps=self.num_basis)
        self.centers = torch.nn.Parameter(centers0)
        gamma0 = float(self.num_basis) / max(1e-12, self.r_max) ** 2
        # Store unconstrained; apply softplus in forward to keep gamma > 0.
        inv = gamma0 if gamma0 > 20.0 else math.log(max(1e-12, math.expm1(gamma0)))
        self._gamma_unconstrained = torch.nn.Parameter(torch.full((self.num_basis,), float(inv)))

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        centers = _gaussian_centers(self.centers, self.r_max, self.num_basis)
        gamma = torch.nn.functional.softplus(self._gamma_unconstrained).clamp(min=1e-12)
        diff = r.unsqueeze(-1) - centers.unsqueeze(0)
        return torch.exp(-gamma.unsqueeze(0) * diff * diff)


class BesselRBF(torch.nn.Module):
    """
    Spherical Bessel (j0-like) radial basis:

      e_n(r) = sqrt(2/r_max) * sin(n*pi*r/r_max) / r

    Better orthogonality than Gaussians; physically motivated by radial solutions to
    the Schrodinger equation in spherical coordinates (used in DimeNet/GemNet).
    """

    def __init__(self, num_basis: int, r_max: float):
        super().__init__()
        if num_basis < 1:
            raise ValueError("num_basis must be >= 1")
        self.num_basis = int(num_basis)
        self.r_max = float(r_max)
        n = torch.arange(1, self.num_basis + 1, dtype=torch.get_default_dtype())
        self.register_buffer("freq", n * (math.pi / max(1e-12, self.r_max)))
        self.register_buffer(
            "norm",
            torch.tensor(math.sqrt(2.0 / max(1e-12, self.r_max)), dtype=torch.get_default_dtype()),
        )

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        rr = r.clamp(min=1e-12)
        x = rr.unsqueeze(-1) * self.freq.unsqueeze(0)
        return self.norm * torch.sin(x) / rr.unsqueeze(-1)


def _make_e3mu_rbf(cfg: Optional["ModelConfig"], num_basis: int, r_max: float) -> torch.nn.Module:
    """Factory: return an RBF module based on cfg.rbf_type (default 'gaussian')."""
    rbf_type = "gaussian"
    if cfg is not None:
        try:
            rbf_type = str(getattr(cfg, "rbf_type", rbf_type) or rbf_type).strip().lower()
        except Exception:
            rbf_type = "gaussian"

    if rbf_type in ("gaussian", "g", "gauss"):
        return GaussianRBF(num_basis, r_max)
    elif rbf_type in ("trainable_gaussian", "trainable-gaussian", "learnable_gaussian", "tg"):
        return TrainableGaussianRBF(num_basis, r_max)
    elif rbf_type in ("bessel", "b"):
        return BesselRBF(num_basis, r_max)
    else:
        raise ValueError(
            f"Unknown rbf_type: {rbf_type!r} (expected 'gaussian', 'trainable_gaussian', or 'bessel')"
        )


def _smooth_scalar_bound(value: torch.Tensor, max_abs: float = 32.0) -> torch.Tensor:
    """Near-identity smooth saturation for invariant scalar channels."""
    cap = float(max_abs)
    return value * torch.rsqrt(1.0 + torch.square(value / cap))


def _smooth_equivariant_bound(value: torch.Tensor, max_norm: float = 100.0) -> torch.Tensor:
    """Bound an irreducible feature by an invariant norm-preserving scale.

    Component-wise clipping would break rotational equivariance. This radial
    map leaves small features unchanged and smoothly saturates only unusually
    large vector/tensor channels before their polynomial couplings overflow.
    """
    cap = float(max_norm)
    # Use the squared norm directly. ``vector_norm`` has an undefined derivative
    # at the all-zero vectors used to initialize equivariant channels.
    norm_squared = torch.sum(value * value, dim=-1, keepdim=True)
    scale = torch.rsqrt(1.0 + norm_squared / (cap * cap))
    return value * scale

def _equivariant_neighbor_average(
    values: torch.Tensor,
    source: torch.Tensor,
    num_nodes: int,
    neighbor_mass: Optional[torch.Tensor],
) -> torch.Tensor:
    if neighbor_mass is None:
        return scatter_mean(values, source, dim_size=num_nodes)
    while neighbor_mass.ndim < values.ndim:
        neighbor_mass = neighbor_mass.unsqueeze(-1)
    return scatter_sum(values, source, dim_size=num_nodes) / neighbor_mass


def _bloch_neighbour(value, transfer):
    """Translate the three real harmonic samples of a gathered neighbour.

    Always operate after gathering. The phase belongs to a specific image
    edge, even for a bond connecting two images of the same site. The
    constant component is preserved exactly by taking differences first.
    """
    size = transfer.shape[0]
    if not size:
        return value
    swap = torch.swapaxes if torch.is_tensor(value) else mx.swapaxes
    a = swap(value.reshape(3, size, -1), 0, 1)
    base = a[:, :1]
    return swap(base + transfer @ (a[:, 1:]-base), 0, 1).reshape(value.shape)


def _core_chunks(values: torch.Tensor, count: int):
    if torch.jit.is_scripting():
        # An energy-only export consumes just the scalar gate in the final
        # layer. Some JIT versions prune unused chunk outputs *also* in its
        # symbolic backward, shrinking the gradient on subsequent MD frames.
        width = values.size(1)//count
        return [values.narrow(1, i*width, width) for i in range(count)]
    return torch.chunk(values, count, dim=-1)
