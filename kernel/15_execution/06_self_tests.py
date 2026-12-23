

def _load_regression_suite() -> Optional[Any]:
    """Lazily load the companion ``tests/test_kernel_regression.py`` module if present."""
    suite_path = Path(__file__).resolve().parent / "tests" / "test_kernel_regression.py"
    if not suite_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("e3mu_kernel_regression", str(suite_path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_physics_self_tests(*, seed: int = 7, output_json: Optional[str] = None, extended: bool = True) -> Dict[str, Any]:
    """Run deterministic Float64 symmetry, conservation, and finite-difference physics checks.

    Args:
        seed: Deterministic random seed (default ``7``).
        output_json: Optional file path to serialize the structured JSON report.
        extended: When ``True`` and ``tests/test_kernel_regression.py`` is present,
            also execute all extended optical, band, EPC, strain, and parity checks.

    Returns:
        Structured ``e3mu-self-test-v1`` dictionary containing per-check errors,
        acceptance thresholds, pass flags, and ``all_passed``.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        z_table = AtomicNumberTable([26])
        positions = np.asarray([[-1.0, 0.0, 0.0], [1.0, 0.2, 0.1], [.15, 1.9, -.43]], dtype=float)
        spins = np.asarray([[0.0, 0.0, 1.0], [0.3, 0.0, -math.sqrt(0.91)], [0., 1., 0.]], dtype=float)
        config = Configuration(
            atomic_numbers=np.asarray([26, 26, 26]),
            positions=positions,
            properties={"field": np.asarray([0.01, -0.02, 0.005]), "total_charge": 0.0, "spins": spins},
            property_weights={"spins": 1.0},
            cell=np.eye(3) * 20.0,
            pbc=(False, False, False),
        )
        model_config = ModelConfig(
            num_channels=8,
            num_radial_basis=4,
            num_interactions=1,
            enable_qeq=True,
            enable_spin=True,
            enable_dmi=True,
            enable_film=True,
            coupling_iterations=2,
            dtype="float64",
        )
        model = MixedGranularityE3GNN(
            z_table=z_table,
            atomic_energies_1d=np.zeros(1),
            cfg=model_config,
        ).double().eval()

        def _predict(pos: np.ndarray, spin: np.ndarray, transform: Optional[np.ndarray] = None) -> Dict[str, torch.Tensor]:
            cfg_local = Configuration(
                atomic_numbers=config.atomic_numbers,
                positions=np.asarray(pos, dtype=float),
                properties={
                    "field": (
                        config.properties["field"]
                        if transform is None
                        else np.asarray(config.properties["field"]) @ transform.T
                    ),
                    "total_charge": 0.0,
                    "spins": np.asarray(spin, dtype=float),
                },
                property_weights={"spins": 1.0},
                cell=np.eye(3) * 20.0,
                pbc=(False, False, False),
            )
            graph = AtomicData.from_config(cfg_local, z_table=z_table, cutoff=model_config.r_max)
            batch = _TGBatch.from_data_list([graph])
            return model(batch, training=False, compute_forces=True, compute_bec=True, retain_graph=False)

        with torch.no_grad():
            model.spin_layer.bond_dmi.copy_(torch.linspace(.025, .13, model_config.num_channels))
            for head in (model.spin_layer.j_head, model.spin_layer.di_gate, model.spin_layer.dmi_gate):
                weight = head[-1].weight
                weight.copy_(torch.linspace(.01, .08, weight.numel()).reshape_as(weight))
                head[-1].bias.fill_(.03)
        base = _predict(positions, spins)
        angle = 0.71
        rotation = np.asarray(
            [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]
        )
        rotated = _predict(positions @ rotation.T, spins @ rotation.T, rotation)
        reflection = np.diag([-1.0, 1.0, 1.0])
        reflected_spins = np.linalg.det(reflection) * (spins @ reflection.T)
        reflected = _predict(positions @ reflection.T, reflected_spins, reflection)
        reversed_spin = _predict(positions, -spins)

        def _max_error(left: torch.Tensor, right: torch.Tensor) -> float:
            return float(torch.max(torch.abs(left.detach().cpu() - right.detach().cpu())))

        rotation_force_target = base["forces"] @ torch.as_tensor(rotation.T)
        rotation_dipole_target = base["dipole"] @ torch.as_tensor(rotation.T)
        rotation_alpha_target = torch.einsum(
            "ij,bjk,lk->bil", torch.as_tensor(rotation), base["polarizability"], torch.as_tensor(rotation)
        )
        reflection_force_target = base["forces"] @ torch.as_tensor(reflection.T)
        reflection_dipole_target = base["dipole"] @ torch.as_tensor(reflection.T)
        reflection_alpha_target = torch.einsum(
            "ij,bjk,lk->bil", torch.as_tensor(reflection), base["polarizability"], torch.as_tensor(reflection)
        )

        epsilon = 1e-5
        plus = positions.copy(); plus[0, 0] += epsilon
        minus = positions.copy(); minus[0, 0] -= epsilon
        e_plus = float(_predict(plus, spins)["energy"].detach())
        e_minus = float(_predict(minus, spins)["energy"].detach())
        finite_difference_force = -(e_plus - e_minus) / (2.0 * epsilon)
        autograd_force = float(base["forces"][0, 0].detach())
        charge_error = float(abs(torch.sum(base["charges"]).detach()))

        periodic_cell = np.diag([6.0, 6.2, 6.4])
        periodic_config = Configuration(
            atomic_numbers=config.atomic_numbers[:2],
            positions=np.asarray([[0.7, 0.8, 0.9], [2.0, 1.6, 1.3]]),
            properties={"field": np.zeros(3), "total_charge": 0.0},
            property_weights={},
            cell=periodic_cell,
            pbc=(True, True, True),
        )
        periodic_graph = AtomicData.from_config(
            periodic_config, z_table=z_table, cutoff=model_config.r_max
        )
        periodic_batch = _TGBatch.from_data_list([periodic_graph])
        periodic_output = model(
            periodic_batch,
            training=False,
            compute_forces=False,
            compute_stress=True,
            use_response_terms=False,
            retain_graph=False,
        )
        predicted_stress = periodic_output["stress"][0].detach()

        def _strained_energy(strain_xx: float) -> float:
            deformation = np.eye(3)
            deformation[0, 0] += float(strain_xx)
            deformed = Configuration(
                atomic_numbers=periodic_config.atomic_numbers,
                positions=periodic_config.positions @ deformation.T,
                properties=dict(periodic_config.properties),
                property_weights={},
                cell=periodic_cell @ deformation.T,
                pbc=(True, True, True),
            )
            graph = AtomicData.from_config(
                deformed,
                z_table=z_table,
                cutoff=model_config.r_max,
                topology=(
                    periodic_graph.edge_index.detach().cpu().numpy(),
                    periodic_graph.shifts.detach().cpu().numpy()
                    @ deformation.T,
                ),
            )
            output = model(
                _TGBatch.from_data_list([graph]),
                training=False,
                compute_forces=False,
                compute_stress=False,
                use_response_terms=False,
            )
            return float(output["energy"][0].detach())

        strain_step = 2e-5
        stress_fd_xx = (
            _strained_energy(strain_step) - _strained_energy(-strain_step)
        ) / (2.0 * strain_step * abs(float(np.linalg.det(periodic_cell))))
        checks = {
            "rotation_energy": _max_error(rotated["energy"], base["energy"]),
            "rotation_force": _max_error(rotated["forces"], rotation_force_target),
            "rotation_dipole": _max_error(rotated["dipole"], rotation_dipole_target),
            "rotation_polarizability": _max_error(rotated["polarizability"], rotation_alpha_target),
            "dmi_rotation": _max_error(rotated["DMIij"], base["DMIij"] @ torch.as_tensor(rotation.T)),
            "dmi_reflection": _max_error(reflected["DMIij"], -base["DMIij"] @ torch.as_tensor(reflection.T)),
            "dmi_spin_reversal": _max_error(reversed_spin["DMIij"], base["DMIij"]),
            "reflection_energy": _max_error(reflected["energy"], base["energy"]),
            "reflection_force": _max_error(reflected["forces"], reflection_force_target),
            "reflection_dipole": _max_error(reflected["dipole"], reflection_dipole_target),
            "reflection_polarizability": _max_error(reflected["polarizability"], reflection_alpha_target),
            "time_reversal_nonzero_field": float(not (base["effective_field"].detach().abs().max() > 1e-6)),
            "time_reversal_energy": _max_error(reversed_spin["energy"], base["energy"]),
            "time_reversal_effective_field": _max_error(
                reversed_spin["effective_field"], -base["effective_field"]
            ),
            "charge_conservation": charge_error,
            "force_finite_difference": abs(finite_difference_force - autograd_force),
            "stress_finite_difference": abs(
                stress_fd_xx - float(predicted_stress[0, 0])
            ),
            "stress_symmetry": _max_error(
                predicted_stress, predicted_stress.T
            ),
            "qeq_residual": float(torch.max(base["qeq_residual"]).detach()),
        }
        thresholds = {
            name: (
                2e-5
                if name in {"force_finite_difference", "stress_finite_difference"}
                else 2e-8
            )
            for name in checks
        }
        if _mlx_is_available():
            with compute_engine_scope("mlx"):
                native = _predict(positions, spins)
                reversed_native = _predict(positions, -spins)
            for key in ("energy_spin", "effective_field", "magnetic_moments", "DMIij"):
                name = "trained_spin_backend_" + key
                checks[name] = _max_error(native[key], base[key])
                thresholds[name] = 1e-8
            checks["native_time_reversal_effective_field"] = _max_error(reversed_native["effective_field"], -native["effective_field"])
            thresholds["native_time_reversal_effective_field"] = 2e-8
        lower: Dict[str, float] = {}
        if extended:
            suite = _load_regression_suite()
            if suite is not None and hasattr(suite, 'run_extended_self_checks'):
                lower = suite.run_extended_self_checks(checks, thresholds)
        checks["dmi_amplitude"] = float(base["DMIij"].detach().abs().max())
        thresholds["dmi_amplitude"] = 1.e-9
        lower["dmi_amplitude"] = thresholds["dmi_amplitude"]
        passed = {name: bool(math.isfinite(value) and
                             (value >= thresholds[name] if name in lower else value <= thresholds[name]))
                  for name, value in checks.items()}
        report = {
            "schema": "e3mu-self-test-v1",
            "created_at": _now(),
            "checks": checks,
            "thresholds": thresholds,
            "lower_bound_checks": sorted(lower),
            "passed": passed,
            "all_passed": bool(all(passed.values())),
        }
        if output_json:
            output = Path(output_json).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        return report
    finally:
        torch.set_default_dtype(previous_dtype)


def _fmt_p(v: Any) -> str:
    """Format a parameter value for display in the auto-search treeview."""
    if isinstance(v, bool):  return "T" if v else "F"
    if isinstance(v, float): return f"{v:.4g}"
    return str(v)


class GuiLogger:
    """Thread-safe logger that buffers messages before inserting them into Tk."""
    def __init__(self, text): self.text = text; self.q = queue.Queue()
    def log(self, msg): self.q.put(msg)
    def pump(self):
        for _ in range(200):
            if self.q.empty():
                break
            self.text.insert("end", self.q.get() + "\n")
            self.text.see("end")
