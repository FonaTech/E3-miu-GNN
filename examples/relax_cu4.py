"""Relax a displaced atom in a fixed cubic cell of face-centered cubic copper on the shipped base potential."""
import argparse
import json
from pathlib import Path

import ase
import numpy as np
import torch
from ase.build import bulk
from ase.optimize import BFGS

from e3mu.calculator import E3MUCalculator


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models" / "base model with E-MAE 0.1428eV_atoms.pt"


def relax(checkpoint=CHECKPOINT, tolerance=1.0e-4):
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    reference = atoms.positions.copy()
    atoms.positions[0] += [0.04, -0.025, 0.015]
    atoms.calc = E3MUCalculator(checkpoint, device="cpu", log=lambda _: None)

    def frame():
        displacements = atoms.positions - reference
        displacements -= displacements.mean(axis=0)
        forces = atoms.get_forces()
        return dict(energy_eV=atoms.get_potential_energy(),
                    max_force_eV_per_A=float(np.linalg.norm(forces, axis=1).max()),
                    max_displacement_A=float(np.linalg.norm(displacements, axis=1).max()),
                    positions_A=atoms.positions.tolist(), forces_eV_per_A=forces.tolist())

    initial = frame()
    driver = BFGS(atoms, logfile=None, maxstep=0.06)
    if not driver.run(fmax=tolerance, steps=200):
        raise RuntimeError("BFGS reached the step limit before force convergence.")
    return dict(cell_A=atoms.cell.array.tolist(), checkpoint=Path(checkpoint).name, mode=atoms.calc.model_mode,
                precision=str(atoms.calc.dtype), torch=str(torch.__version__), ase=ase.__version__,
                tolerance_eV_per_A=tolerance, steps=driver.nsteps, initial=initial, relaxed=frame())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = json.dumps(relax(args.checkpoint), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)
