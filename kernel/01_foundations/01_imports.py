#!/usr/bin/env python3
# Single-file navigation index (exact live line numbers).
# 01  ModelConfig L9715  TrainConfig L51245  DatasetKeys L976  resolve_device L673
# 02  Configuration L1447  AtomicData L1620  HDF5StreamPlan L2912  DatasetAdapter L86225
# 03  PeriodicGeometry L11132  BackboneState L11223  FastEquivariantCoreO3 L10811  EquivariantEdgeReadout L11289
# 04  PhysicsSocket L11707  SocketRegistry L11834  SocketRouter L86483  PESCoreSocket L12166
# 05  ElectrostaticsQEqSocket L12227  D4DispersionSocket L12292  ElasticMechanicsSocket L12325  StaticEMSocket L12349
# 06  UniversalOpticalKernel L14395  LinearOpticsRPASocket L16059  ExcitonBSESocket L16130  NonlinearSHGSocket L16163
# 07  SpinHamiltonianSocket L16191  BandHamiltonianSocket L31327  BandOpticalBaselineSolver L28299
# 08  ElectronPhononSocket L16240  CoupledForceConstants L32486  ExactADSupercellEngine L32713  QuantumWindowEngine L38272
# 09  UniversalL1Potential L39341  EquivariantAdapter L39533  DualLayerFieldModel L42431  MixedGranularityE3GNN L43613
# 10  MLXEngine L50080  train_dual_layer L65378  evaluate_checkpoint L70486  predict_structures L85293
# 11  run_physics_self_tests L71123  ModernE3MUGui L78829  DynamicSocketPanel L78367  TkDynamicSocketPanel L73280
# 12  GuiFieldRegistry L87012  GuiSessionController L87145  _build_cli_parser L87568  main L87758

"""
E3-miu-GNN — Socket-v6 atomistic physics kernel
========================================================================

The default model uses a mixed-granularity E(3)-equivariant
graph neural network across 0D molecules, 1D wires, 2D sheets, and 3D crystals.

Attribution & License:
    Software attribution: Yufeng Zhan and Guohua Hu.
    Offered under the E3-miu-GNN Research and Non-Commercial License v1.0.

Architecture Overview:
    One shared E(3)-equivariant backbone (``UniversalL1Potential`` +
    ``BackboneState`` + ``EquivariantEdgeReadout`` + ``EquivariantAdapter``) drives
    11 physics sockets and the polarization step in the execution plan.

    - Stage 1 (Conservative Total-Energy Ledger ``_hamiltonian_energy``):
        ``pes_core``            — Short-range PES, intensive Q/N ``condition_charge``,
                                  0D-3D stresses (``stress``, ``stress_sheet``,
                                  ``stress_wire``), and smooth areal binding energy.
        ``electrostatics_qeq``  — Helmert-projected QEq (0D Gaussian, 1D wire Ewald,
                                  2D Yeh-Berkowitz ``ew3dc``, 3D Ewald/PME).
        ``polarization_deq``    — Symmetric-solve Thole self-consistent induced dipoles.
        ``d4_dispersion``       — Charge-dependent molecular & periodic DFT-D4.
        ``spin_hamiltonian``    — Time-reversal-even J, traceless Di, exchange-odd DMI,
                                  coupled back via bounded parity-safe FiLM feedback.

    - Stage 2 (Causal Mechanics, Linear/Nonlinear Optics & Electronic Structure):
        ``elastic_mechanics``   — Projected stiffness and strain derivatives with ionic relaxation.
        ``static_em``           — Zero-field dipole, electronic/ionic/relaxed alpha, BEC.
        ``linear_optics_rpa``   — ``UniversalOpticalKernel`` (v12): retarded continuum
                                  poles, Kramers-Kronig & UHP broadening, TRK f-sum
                                  L8 budget, paired bare-IPA -> Dyson local-field RPA.
        ``exciton_bse``         — Transverse-congruence BSE exciton ladder & scissors.
        ``nonlinear_shg``       — Parity-odd SHG (centrosymmetric = 0, static Kleinman,
                                  exchange-odd bond polarizability, SO(3) 5-sector loss).
        ``band_hamiltonian``    — Real-space H(R)/S(R) + SOC, Bloch bands, Kubo-Greenwood
                                  & Aversa-Sipe baselines, complex Liouville optics.

    - Stage 3 (Coupled Lattice Dynamics):
        ``epc_socket``          — Short-range 3-center Pulay derivatives + metal-gated
                                  polar Frohlich EPC, backed by ``ExactADSupercellEngine``,
                                  ``CoupledForceConstants``, and ``QuantumWindowEngine``.

Dual-Backend Execution:
    - PyTorch (CPU / CUDA / MPS): canonical autograd reference implementation.
    - Apple Silicon ``MLXEngine``: native Metal GPU (FP32, ``MLX_ENABLE_TF32=0``
      precision guard on M5+ NAX GPUs) & MLX CPU (FP64) via ``_MLXBridgeFunction``.

Public Interfaces:
    - Python API : ``ModelConfig``, ``TrainConfig``, ``MixedGranularityE3GNN``,
                   ``MLXEngine``, ``train_dual_layer``, ``evaluate_checkpoint``,
                   ``predict_structures``, ``run_physics_self_tests``, ``e3mu``.
    - CLI        : ``python3 E3_miu_GNN.py {train,train-2d,evaluate,evaluate-2d,predict,
                   prepare-optics,self-test,gui,gui-tk}`` (see ``--help``).
    - Desktop UI : ``ModernE3MUGui`` (PyQt6) and ``App`` (Tkinter), both driven by
                   ``GuiFieldRegistry`` and ``SocketRouter`` (``e3mu-gui-config-v6``).
    - Regression : The extended suite lives in ``tests/test_kernel_regression.py``.
"""

# ══════════════════════════════════════════════════════════════════════════
# SECTION: Imports
# Standard library, third-party scientific stack, ASE, and PyG dependencies.
# ══════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import ast
import argparse
import collections
import copy
import dataclasses
import gc
import hashlib
import importlib.util
import io
import itertools
import json
import math
import weakref
import os
import platform
import queue
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import functools
import time
import traceback
import warnings
from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, astuple, dataclass, field, replace
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

try:
    from scipy.spatial import cKDTree as _SciPyKDTree
except Exception:
    _SciPyKDTree = None

try:
    import tkinter as tk
    import tkinter.font as tkfont
    from tkinter import filedialog, messagebox, ttk
    HAS_TKINTER = True
except ImportError:
    HAS_TKINTER = False

    class _UnavailableTkWidget:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError(
                "Tkinter is unavailable. Install the platform Tk package or use "
                "the headless e3mu API."
            )

    class _UnavailableTkModule:
        Tk = _UnavailableTkWidget
        Canvas = _UnavailableTkWidget
        Frame = _UnavailableTkWidget
        Label = _UnavailableTkWidget
        Text = _UnavailableTkWidget
        PanedWindow = _UnavailableTkWidget
        Variable = _UnavailableTkWidget
        StringVar = _UnavailableTkWidget
        BooleanVar = _UnavailableTkWidget
        TclError = RuntimeError

    class _UnavailableTkNamespace:
        def __getattr__(self, _name: str) -> Any:
            return _UnavailableTkWidget

    tk = _UnavailableTkModule()  # type: ignore[assignment]
    tkfont = _UnavailableTkNamespace()  # type: ignore[assignment]
    ttk = _UnavailableTkNamespace()  # type: ignore[assignment]
    filedialog = _UnavailableTkNamespace()  # type: ignore[assignment]
    messagebox = _UnavailableTkNamespace()  # type: ignore[assignment]

from ase import Atoms
from ase.data import atomic_numbers as ASE_ATOMIC_NUMBERS
from ase.data import chemical_symbols as ASE_CHEMICAL_SYMBOLS
from ase.io.extxyz import key_val_str_to_dict
from ase.neighborlist import neighbor_list

from torch_geometric.data import Batch as _TGBatch
from torch_geometric.data import Data as _TGData

try:
    from PyQt6 import QtCore, QtGui, QtWidgets
    HAS_PYQT6 = True
except Exception:
    class _UnavailableQtBase:
        pass

    class _UnavailableQtSignal:
        def connect(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def emit(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class _UnavailableQtCore:
        QObject = _UnavailableQtBase

        @staticmethod
        def pyqtSignal(*_args: Any, **_kwargs: Any) -> _UnavailableQtSignal:
            return _UnavailableQtSignal()

        @staticmethod
        def pyqtProperty(_value_type: Any) -> Callable[[Any], property]:
            return lambda getter: property(getter)

        @staticmethod
        def pyqtSlot(*_args: Any, **_kwargs: Any) -> Callable[[Any], Any]:
            return lambda function: function

    class _UnavailableQtWidgets:
        QAbstractButton = _UnavailableQtBase
        QComboBox = _UnavailableQtBase
        QFrame = _UnavailableQtBase
        QMainWindow = _UnavailableQtBase
        QStyledItemDelegate = _UnavailableQtBase
        QWidget = _UnavailableQtBase
        QLabel = _UnavailableQtBase
        QCheckBox = _UnavailableQtBase
        QPushButton = _UnavailableQtBase
        QSpinBox = _UnavailableQtBase
        QDoubleSpinBox = _UnavailableQtBase
        QLineEdit = _UnavailableQtBase
        QGroupBox = _UnavailableQtBase
        QVBoxLayout = _UnavailableQtBase
        QHBoxLayout = _UnavailableQtBase
        QGridLayout = _UnavailableQtBase
        QScrollArea = _UnavailableQtBase
        QTabWidget = _UnavailableQtBase
        QProgressBar = _UnavailableQtBase
        QTextEdit = _UnavailableQtBase
        QSlider = _UnavailableQtBase
        QRadioButton = _UnavailableQtBase
        QSplitter = _UnavailableQtBase
        QToolButton = _UnavailableQtBase
        QMenuBar = _UnavailableQtBase
        QMenu = _UnavailableQtBase
        QAction = _UnavailableQtBase
        QStatusBar = _UnavailableQtBase
        QDialog = _UnavailableQtBase
        QMessageBox = _UnavailableQtBase
        QFileDialog = _UnavailableQtBase
        QColorDialog = _UnavailableQtBase
        QFontDialog = _UnavailableQtBase

        def __getattr__(self, name: str) -> Any:
            # Return the base stub for any other QtWidgets class
            return _UnavailableQtBase

    QtCore = _UnavailableQtCore()  # type: ignore[assignment]
    QtGui = object()  # type: ignore[assignment]
    QtWidgets = _UnavailableQtWidgets()  # type: ignore[assignment]
    HAS_PYQT6 = False

# Optional physics/data backends. The core model remains importable without them;
# enabling the corresponding layer raises a focused dependency error.
try:
    import h5py
    HAS_H5PY = True
except Exception:
    h5py = None  # type: ignore[assignment]
    HAS_H5PY = False

try:
    import pyarrow.parquet as _pyarrow_parquet
    HAS_PYARROW = True
except Exception:
    _pyarrow_parquet = None  # type: ignore[assignment]
    HAS_PYARROW = False

try:
    import torchpme
    HAS_TORCHPME = True
except Exception:
    torchpme = None  # type: ignore[assignment]
    HAS_TORCHPME = False

try:
    import tad_dftd4
    HAS_TAD_DFTD4 = True
except Exception:
    tad_dftd4 = None  # type: ignore[assignment]
    HAS_TAD_DFTD4 = False

try:
    import dftd4 as _official_dftd4
    HAS_OFFICIAL_DFTD4 = True
except Exception:
    _official_dftd4 = None  # type: ignore[assignment]
    HAS_OFFICIAL_DFTD4 = False


# alpha[Ang^3] * E[V/Ang]^2 * this factor gives energy in eV.
ALPHA_VOLUME_TO_EV_PER_FIELD2 = 0.06944615422483141
COULOMB_EV_ANGSTROM = 14.3996454784255
MU_B_EV_PER_TESLA = 5.7883817982e-5
# Exact SI conversion for polarization/strain response: 1 e/Angstrom^2.
E_PER_ANGSTROM2_TO_C_PER_M2 = 16.02176634
# MPtrj and VASP publish compressive-positive raw stress in kBar.  The model
# uses tensile-positive Cauchy stress in eV/Angstrom^3, hence the minus sign.
VASP_KBAR_TO_EV_PER_ANGSTROM3 = -0.0006241509074460763
HDF5_SCHEMA_VERSION = "e3mu-hdf5-v1"
COMPOSITE_HDF5_SCHEMA_VERSION = "e3mu-composite-hdf5-v1"
OMAT24_BYTE_SHARD_SCHEMA_VERSION = "hdf5-byte-shards-v1"
OMAT24_MATERIALIZED_SCHEMA_VERSION = "hdf5-materialized-parquet-v1"
OMAT24_PACKED_SCHEMA_VERSION = "hdf5-packed-structures-v1"
HDF5_CANONICAL_ROOT_GROUPS: Tuple[str, ...] = (
    "structures",
    "labels",
    "masks",
    "metadata",
)
HDF5_METADATA_FIELDS: Tuple[str, ...] = (
    "source",
    "method_id",
    "system_id",
    "group_id",
    "split",
    "sample_id",
    "parent_id",
    "domain",
    "energy_reference",
    "elastic_ion_mode",
    "shg_energy_reference",
    "bse_resonant_reference",
    "gap_method",
    "provenance_id",
    "dataset_role",
    "curriculum_role",
    "response_family_id",
    "perturbation_id",
    "configuration_type",
    "config_type",
    "stress_method_id",
    "stress_convention",
)
_TORCH_RUNTIME_LOCK = threading.RLock()


@contextmanager
def _isolated_torch_runtime() -> Any:
    """Keep selection of an inference engine local, also on failed exports."""
    with _TORCH_RUNTIME_LOCK, compute_engine_scope(compute_engine()):
        previous_threads = torch.get_num_threads()
        previous_dtype = torch.get_default_dtype()
        cpu_rng_state = torch.random.get_rng_state()
        try:
            yield
        finally:
            if previous_threads != torch.get_num_threads():
                torch.set_num_threads(previous_threads)
            torch.set_default_dtype(previous_dtype)
            torch.random.set_rng_state(cpu_rng_state)


@contextmanager
def _temporary_default_dtype(dtype: Union[str, torch.dtype]) -> Any:
    """Temporarily set torch default dtype, restoring on exit (even on exception)."""
    previous_dtype = torch.get_default_dtype()
    try:
        if isinstance(dtype, str):
            if dtype == "float32":
                torch.set_default_dtype(torch.float32)
            elif dtype == "float64":
                torch.set_default_dtype(torch.float64)
            else:
                raise ValueError(f"Unsupported dtype string: {dtype}")
        else:
            torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(previous_dtype)

# Optional MACE neighborhood builder — faster and PBC-correct compared to ASE.
# Falls back to ase.neighborlist transparently when mace is not installed.
HAS_MACE_NEIGHBORHOOD = False
_mace_get_neighborhood = None
try:
    from mace.data.neighborhood import get_neighborhood as _get_neighborhood

    _mace_get_neighborhood = _get_neighborhood
    HAS_MACE_NEIGHBORHOOD = True
except Exception:
    HAS_MACE_NEIGHBORHOOD = False
