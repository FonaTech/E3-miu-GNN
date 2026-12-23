"""Stable Python API for E3-miu-GNN checkpoints and workflows."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.optimize import BFGS, FIRE

from ._backend import get_backend
from .calculator import E3MUCalculator, recommended_model_mode


API_SCHEMA_VERSION = "e3mu-api-v1"
MODEL_MANIFEST_SCHEMA = "e3mu-model-manifest-v1"
PREDICTION_SCHEMA = "e3mu-prediction-v1"
TASK_SCHEMA = "e3mu-task-v1"


def to_jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return to_jsonable(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _sha256(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(
    checkpoint: Union[str, Path],
    *,
    allow_unsafe_legacy: bool = False,
) -> torch.nn.Module:
    backend = get_backend()
    return backend.DualLayerFieldModel.load(
        str(Path(checkpoint).expanduser()),
        map_location="cpu",
        allow_unsafe_legacy=bool(allow_unsafe_legacy),
    )


def _model_outputs(model: torch.nn.Module, recommended_mode: str) -> Dict[str, Any]:
    backend = get_backend()
    cfg = getattr(model, "cfg", None)
    mixed = isinstance(model, backend.MixedGranularityE3GNN)
    potential = [
        "energy", "forces", "stress", "stress_sheet", "stress_wire",
        "stiffness_sheet", "binding_energy_areal", "static_polarizability_reduced",
        "stress_l1", "stress_l2", "stress_l3", "stress_dispersion",
        "dipole", "polarizability", "bec", "piezoelectric",
    ]
    if mixed:
        potential.extend(
            [
                "charges",
                "atomic_dipoles",
                "atomic_polarizability",
                "c6",
                "Jij",
                "Di",
                "DMIij",
                "magnetic_moments",
                "effective_field",
                "magnetoelastic_stress",
                "optical_prior_egap",
                "optical_prior_metal",
                "rpa_spectrum",
                "bse_spectrum",
                "shg_spectrum",
            ]
        )
    active = set(getattr(model, "active_sockets", ()) or ())
    spin = bool(getattr(cfg, "enable_spin", False) and "spin_hamiltonian" in active)
    recommended = ["energy", "forces"]
    metadata = getattr(model, "checkpoint_metadata", {})
    loss_weights = metadata.get("loss_weights", {}) if isinstance(metadata, Mapping) else {}
    try:
        if isinstance(loss_weights, Mapping) and float(loss_weights.get("w_stress", 0.0)) > 0.0:
            recommended.append("stress")
    except (TypeError, ValueError):
        pass
    if recommended_mode == "full_coupled":
        try:
            if isinstance(loss_weights, Mapping) and float(loss_weights.get("w_piezoelectric", 0.0)) > 0.0:
                recommended.append("piezoelectric")
            if spin and isinstance(loss_weights, Mapping) and float(loss_weights.get("w_magnetoelastic", 0.0)) > 0.0:
                recommended.append("magnetoelastic_stress")
        except (TypeError, ValueError):
            pass
        recommended.extend(["dipole", "polarizability", "bec"])
        if "electrostatics_qeq" in active and getattr(model, "qeq", None) is not None:
            recommended.append("charges")
        if bool(getattr(cfg, "enable_deq", False)):
            recommended.extend(["atomic_dipoles", "atomic_polarizability"])
        if getattr(cfg, "enable_d4", False) and "d4_dispersion" in active:
            recommended.append("c6")
        if spin:
            recommended.extend(["Jij", "Di", "magnetic_moments", "effective_field"])
            if getattr(cfg, "enable_dmi", False):
                recommended.append("DMIij")
    return {
        "potential": sorted(set(potential)),
        "recommended": sorted(set(recommended)),
        "unsupported": ["virial"],
    }


def inspect_checkpoint(
    checkpoint: Union[str, Path],
    *,
    allow_unsafe_legacy: bool = False,
) -> Dict[str, Any]:
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    model = load_checkpoint(path, allow_unsafe_legacy=allow_unsafe_legacy)
    mode, reason = recommended_model_mode(model)
    cfg = getattr(model, "cfg", None)
    metadata = getattr(model, "checkpoint_metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    configured_physics = [
        name
        for name in ("qeq", "pme", "deq", "d4", "spin", "film", "dmi")
        if bool(getattr(cfg, f"enable_{name}", False))
    ]
    elements = [int(value) for value in getattr(model, "z_table_zs", [])]
    try:
        from ase.data import chemical_symbols

        symbols = [chemical_symbols[value] for value in elements]
    except Exception:
        symbols = [str(value) for value in elements]
    parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable_parameter_count = sum(
        int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad
    )
    limitations = [
        "Native stress is conservative, but scientific use requires a checkpoint trained with w_stress > 0.",
        "Piezoelectric and magnetoelastic predictions require their corresponding audited training labels.",
        "SevenNet TorchScript export contains Layer-1 ground energy and forces only.",
    ]
    if mode == "ground_only":
        limitations.append(
            "The selected ground_only surface returns mechanical predictions. Response and spin heads "
            "must not be treated as validated predictions."
        )
    public_metadata_keys = (
        "training_mode",
        "recommended_inference_mode",
        "best_epoch",
        "best_val_loss",
        "validation_score",
        "split",
        "loss_weights",
    )
    public_metadata = {
        key: metadata[key] for key in public_metadata_keys if key in metadata
    }
    return {
        "schema": MODEL_MANIFEST_SCHEMA,
        "ok": True,
        "checkpoint": {
            "path": str(path),
            "sha256": _sha256(path),
            "bytes": int(path.stat().st_size),
            "format": str(getattr(model, "checkpoint_format", "unknown")),
            "schema_version": int(getattr(model, "checkpoint_schema_version", 0) or 0),
        },
        "model": {
            "class": type(model).__name__,
            "config": to_jsonable(asdict(cfg)) if cfg is not None else {},
            "parameter_count": parameter_count,
            "trainable_parameter_count": trainable_parameter_count,
            "elements": elements,
            "chemical_symbols": symbols,
            "cutoff_A": float(getattr(cfg, "r_max", 0.0) or 0.0),
            "dtype": str(getattr(cfg, "dtype", "float32")),
            "configured_physics": configured_physics,
            "active_sockets": sorted(getattr(model, "active_sockets", ()) or ()),
        },
        "inference": {
            "recommended_mode": mode,
            "reason": reason,
            "outputs": _model_outputs(model, mode),
            "limitations": limitations,
        },
        "training_metadata": to_jsonable(public_metadata),
    }


def create_calculator(
    checkpoint_or_model: Union[str, Path, torch.nn.Module],
    **kwargs: Any,
) -> E3MUCalculator:
    return E3MUCalculator(checkpoint_or_model, **kwargs)


def read_structures(path: Union[str, Path], *, index: str = "0") -> List[Atoms]:
    value = ase_read(str(Path(path).expanduser()), index=index)
    if isinstance(value, Atoms):
        return [value]
    return list(value)


def structure_record(atoms: Atoms) -> Dict[str, Any]:
    return {
        "formula": atoms.get_chemical_formula(),
        "atom_count": len(atoms),
        "atomic_numbers": atoms.get_atomic_numbers().astype(int).tolist(),
        "positions_A": np.asarray(atoms.get_positions(), dtype=float).tolist(),
        "cell_A": np.asarray(atoms.get_cell().array, dtype=float).tolist(),
        "pbc": [bool(value) for value in atoms.get_pbc()],
    }


def predict(
    checkpoint_or_model: Union[str, Path, torch.nn.Module],
    atoms: Atoms,
    *,
    device: str = "auto",
    model_mode: str = "auto",
    total_charge: float = 0.0,
    electric_field: Sequence[float] = (0.0, 0.0, 0.0),
    spin_policy: str = "auto",
    properties: Optional[Sequence[str]] = None,
    compile_inference: bool = False,
    allow_unsafe_legacy: bool = False,
    log: Callable[[str], None] = lambda _message: None,
) -> Dict[str, Any]:
    requested = list(properties or ("energy", "forces"))
    forbidden = sorted(set(requested) & {"virial"})
    if forbidden:
        raise NotImplementedError(
            "The native checkpoint does not provide the requested virial tensor: "
            + ", ".join(forbidden)
        )
    calculator = create_calculator(
        checkpoint_or_model,
        device=device,
        model_mode=model_mode,
        total_charge=total_charge,
        electric_field=electric_field,
        spin_policy=spin_policy,
        compile_inference=compile_inference,
        compute_bec="bec" in requested,
        compute_piezoelectric="piezoelectric" in requested,
        compute_stress_components=bool(
            set(requested)
            & {"stress_l1", "stress_l2", "stress_l3", "stress_dispersion"}
        ),
        compute_magnetoelastic="magnetoelastic_stress" in requested,
        allow_unsafe_legacy=allow_unsafe_legacy,
        log=log,
    )
    structure = atoms.copy()
    calculator.calculate(structure, properties=requested)
    missing = [name for name in requested if name not in calculator.results and name not in calculator.last_outputs]
    if missing:
        raise KeyError(f"Requested outputs are unavailable: {', '.join(missing)}")
    selected: Dict[str, Any] = {}
    for name in requested:
        if name in calculator.results:
            selected[name] = calculator.results[name]
        else:
            selected[name] = calculator.last_outputs[name]
    rank = int(np.count_nonzero(structure.pbc))
    alpha_unit = str(getattr(calculator._source_model.cfg, "polarizability_unit", "angstrom3"))
    reduced = ("angstrom^3", "angstrom^2", "angstrom", "dimensionless")[rank]
    stiffness = ("eV", "eV/Angstrom", "eV/Angstrom^2", "eV/Angstrom^3")[rank]
    extra_units = {
        **dict.fromkeys(("energy_short", "energy_qeq", "energy_pme", "energy_d4", "energy_spin",
                         "energy_response", "free_energy", "orbital_hamiltonian", "Jij", "Di", "DMIij",
                         "J_effective", "Di_effective", "DMI_effective", "optical_prior_egap",
                         "optical_prior_exciton", "optical_binding", "band_gap"), "eV"),
        **dict.fromkeys(("domain_activity", "polarization_activity", "dispersion_activity", "spin_activity",
                         "deq_stability_shift", "zero_gap_logit", "zero_gap_prob", "ipa_zero_gap_logit",
                         "ipa_zero_gap_prob", "gap_threshold_used"), "dimensionless"),
        **dict.fromkeys((key for key in selected if key.endswith("_ev")), "eV"),
        "drude_weight": "eV^2*Angstrom^3",
        "deq_iterations": "count",
        "deq_residual": "sqrt(eV)",
        "qeq_stability_shift": "eV/e^2",
        "qeq_residual": "maximum of stationarity error (eV/e) and charge error (e)",
        "coupling_residual_electric": "e",
        "coupling_residual_spin": "mu_B",
        "coupling_residual": "maximum of charge change (e) and moment change (mu_B)",
        "ionic_physical_reduced": reduced,
        "ionic_probed": "boolean",
        "ionic_stable": "boolean",
        "ionic_min_thz2": "THz^2",
        "ionic_unstable_modes": "count",
        "charges": "e",
        "atomic_dipoles": "e*Angstrom",
        "induced_dipoles": "e*Angstrom",
        "atomic_polarizability": alpha_unit,
        "c6": "eV*Angstrom^6",
        "magnetic_moments": "mu_B",
        "effective_field": "eV/spin",
        "spin_pair_index": "dimensionless",
        "elastic_tensor": stiffness,
        "elastic_voigt": stiffness,
        "stiffness_sheet": "N/m",
        "binding_energy_areal": "meV/Angstrom^2",
        "optical_prior_metal": "dimensionless",
        "alpha_static": "angstrom^3",
        "static_polarizability_reduced": reduced,
        "ionic_polarizability_reduced": reduced,
        "relaxed_polarizability_reduced": reduced,
    }
    return {
        "schema": PREDICTION_SCHEMA,
        "ok": True,
        "model": calculator.summary(),
        "structure": structure_record(structure),
        "units": {
            "energy": "eV",
            "forces": "eV/Angstrom",
            "stress": "eV/Angstrom^3 (ASE Voigt order: xx, yy, zz, yz, xz, xy)",
            "stress_sheet": "N/m (full symmetric 3x3 tensor)",
            "stress_wire": "eV/Angstrom (full symmetric 3x3 tensor)",
            "bec": "e (derivative with respect to the input field)",
            "stress_l1": "eV/Angstrom^3 (full symmetric 3x3 tensor)",
            "stress_l2": "eV/Angstrom^3 (full symmetric 3x3 tensor)",
            "stress_l3": "eV/Angstrom^3 (full symmetric 3x3 tensor)",
            "stress_dispersion": "eV/Angstrom^3 (full symmetric 3x3 tensor)",
            "magnetoelastic_stress": "eV/Angstrom^3 (target minus reference spin state)",
            "piezoelectric": "C/m^2 (axes: polarization_i, strain_j, strain_k)",
            "dipole": "e*Angstrom",
            "polarizability": alpha_unit,
            **{name: extra_units[name] for name in selected if name in extra_units},
            "electric_field": "V/Angstrom",
        },
        "results": to_jsonable(selected),
        "components": to_jsonable(calculator.last_components),
    }


def predict_file(
    checkpoint: Union[str, Path],
    structure_path: Union[str, Path],
    *,
    index: str = "0",
    **kwargs: Any,
) -> Dict[str, Any]:
    structures = read_structures(structure_path, index=index)
    results = [predict(checkpoint, atoms, **kwargs) for atoms in structures]
    if len(results) == 1:
        return results[0]
    return {
        "schema": "e3mu-prediction-batch-v1",
        "ok": True,
        "count": len(results),
        "predictions": results,
    }


def relax(
    checkpoint_or_model: Union[str, Path, torch.nn.Module],
    atoms: Atoms,
    *,
    device: str = "auto",
    model_mode: str = "auto",
    total_charge: float = 0.0,
    electric_field: Sequence[float] = (0.0, 0.0, 0.0),
    spin_policy: str = "auto",
    fmax: float = 0.05,
    steps: int = 200,
    optimizer: str = "FIRE",
    trajectory: Optional[Union[str, Path]] = None,
    output_structure: Optional[Union[str, Path]] = None,
    allow_unsafe_legacy: bool = False,
    log: Callable[[str], None] = lambda _message: None,
) -> Dict[str, Any]:
    if not np.isfinite(float(fmax)) or float(fmax) <= 0.0:
        raise ValueError("fmax must be finite and greater than zero")
    if int(steps) <= 0:
        raise ValueError("steps must be greater than zero")
    structure = atoms.copy()
    initial = structure_record(structure)
    calculator = create_calculator(
        checkpoint_or_model,
        device=device,
        model_mode=model_mode,
        total_charge=total_charge,
        electric_field=electric_field,
        spin_policy=spin_policy,
        allow_unsafe_legacy=allow_unsafe_legacy,
        log=log,
    )
    structure.calc = calculator
    optimizer_name = str(optimizer).strip().upper()
    optimizer_class = {"FIRE": FIRE, "BFGS": BFGS}.get(optimizer_name)
    if optimizer_class is None:
        raise ValueError("optimizer must be FIRE or BFGS")
    trajectory_path = str(Path(trajectory).expanduser()) if trajectory else None
    runner = optimizer_class(structure, trajectory=trajectory_path, logfile=None)
    converged = bool(runner.run(fmax=float(fmax), steps=int(steps)))
    energy = float(structure.get_potential_energy())
    forces = np.asarray(structure.get_forces(), dtype=float)
    max_force = float(np.max(np.linalg.norm(forces, axis=1))) if len(forces) else 0.0
    if output_structure:
        ase_write(str(Path(output_structure).expanduser()), structure)
    return {
        "schema": "e3mu-relaxation-v1",
        "ok": True,
        "converged": converged,
        "optimizer": optimizer_name,
        "steps": int(runner.nsteps),
        "fmax_target_eV_per_A": float(fmax),
        "max_force_eV_per_A": max_force,
        "energy_eV": energy,
        "model": calculator.summary(),
        "initial_structure": initial,
        "final_structure": structure_record(structure),
        "forces_eV_per_A": forces.tolist(),
        "trajectory": trajectory_path,
        "output_structure": str(Path(output_structure).expanduser()) if output_structure else None,
    }


def evaluate(
    checkpoint: Union[str, Path],
    dataset: Union[str, Path],
    *,
    split: str = "test",
    batch_size: int = 4,
    device: str = "auto",
    output_json: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    backend = get_backend()
    return to_jsonable(
        backend.evaluate_checkpoint(
            str(Path(checkpoint).expanduser()),
            str(Path(dataset).expanduser()),
            split=split,
            batch_size=int(batch_size),
            device_name=device,
            output_json=str(Path(output_json).expanduser()) if output_json else None,
        )
    )


def run_phonon(
    checkpoint: Union[str, Path],
    structure: Union[str, Path],
    **kwargs: Any,
) -> Dict[str, Any]:
    from Verify_Program_Phonon import compute_phonon_thermo_phonopy

    return to_jsonable(
        compute_phonon_thermo_phonopy(
            model_ckpt=str(Path(checkpoint).expanduser()),
            structure_path=str(Path(structure).expanduser()),
            **kwargs,
        )
    )


def export_sevennet(
    checkpoint: Union[str, Path],
    *,
    output: Optional[Union[str, Path]] = None,
    log: Callable[[str], None] = lambda _message: None,
) -> Dict[str, Any]:
    path = Path(checkpoint).expanduser().resolve()
    manifest = inspect_checkpoint(path)
    backend = get_backend()
    target = (path.with_name(f"{path.stem}_compat_sevennet.pt") if output is None
              else Path(output).expanduser().resolve())
    backend.export_sevennet_torchscript(str(path), log, output=str(target))
    return {
        "schema": "e3mu-sevennet-export-v1",
        "ok": True,
        "source_checkpoint": str(path),
        "output": str(target),
        "sha256": _sha256(target),
        "scope": "ground_only",
        "supported_outputs": ["energy", "forces"],
        "unsupported_outputs": [
            "stress",
            "dipole",
            "polarizability",
            "charges",
            "spin_hamiltonian",
        ],
        "source_manifest": manifest,
    }


def execute_task(task: Mapping[str, Any]) -> Dict[str, Any]:
    if str(task.get("schema", TASK_SCHEMA)) != TASK_SCHEMA:
        raise ValueError(f"task schema must be {TASK_SCHEMA!r}")
    action = str(task.get("action", "")).strip().lower().replace("-", "_")
    options = dict(task.get("options", {})) if isinstance(task.get("options"), Mapping) else {}
    checkpoint = task.get("checkpoint")
    if action == "inspect":
        return inspect_checkpoint(
            checkpoint,
            allow_unsafe_legacy=bool(options.get("allow_unsafe_legacy", False)),
        )
    if action == "predict":
        return predict_file(
            checkpoint,
            task["structure"],
            index=str(options.pop("index", "0")),
            **options,
        )
    if action == "relax":
        structures = read_structures(task["structure"], index=str(options.pop("index", "0")))
        if len(structures) != 1:
            raise ValueError("relax requires exactly one input structure")
        return relax(checkpoint, structures[0], **options)
    if action == "evaluate":
        return evaluate(checkpoint, task["dataset"], **options)
    if action == "phonon":
        return run_phonon(checkpoint, task["structure"], **options)
    if action in ("export_sevennet", "sevennet_export"):
        return export_sevennet(checkpoint, **options)
    raise ValueError(
        "action must be one of: inspect, predict, relax, evaluate, phonon, export_sevennet"
    )


def write_json(path: Union[str, Path], payload: Any, *, pretty: bool = True) -> str:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        to_jsonable(payload), indent=2 if pretty else None, sort_keys=bool(pretty), allow_nan=False,
    )
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temporary = Path(folder) / destination.name
        temporary.write_text(encoded + "\n", encoding="utf-8")
        temporary.replace(destination)
    return str(destination)


__all__ = [
    "API_SCHEMA_VERSION",
    "MODEL_MANIFEST_SCHEMA",
    "PREDICTION_SCHEMA",
    "TASK_SCHEMA",
    "create_calculator",
    "evaluate",
    "execute_task",
    "export_sevennet",
    "inspect_checkpoint",
    "load_checkpoint",
    "predict",
    "predict_file",
    "read_structures",
    "relax",
    "run_phonon",
    "structure_record",
    "to_jsonable",
    "write_json",
]
