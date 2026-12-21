#!/usr/bin/env python3
"""Build and verify the source browser for the single-file E3-miu-GNN kernel."""
from __future__ import annotations

import argparse
import ast
import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "E3_miu_GNN.py"
DEST = ROOT / "kernel"

# A section starts at a named top-level definition or assignment. Changes in
# preceding line counts therefore move the links without changing the filenames.
# Section rows give the anchor, stable filename and short description.
LAYOUT = """
[foundations] Runtime and atomic data
START imports Imports, numerical context and optional dependencies
_now runtime Device selection, units, runtime settings and utilities
DatasetKeys structures Dataset keys, extended XYZ frames and labels
AtomicNumberTable graphs Atomic configurations, neighbour lists and graph construction
HDF5_STRUCTURE_LABELS schema Structure and atom labels, physical units and split identifiers
iter_hdf5_configurations hdf5 HDF5 iteration, streaming plans and subset selection
_BAND_TARGETS quantum_records Orbital, spectral and electron–phonon reference records
[archives] Dataset preparation and sampling
fit_atomic_energies_from_hdf5_plan energy_references Elemental energies and source-specific energy offsets
_default_topology_cache_directory topology Neighbour caches and composite index maps
build_composite_topology_cache datasets Composite topology construction and graph datasets
CompositeStreamPlan streams Byte streams, composite archives and indexing
fit_atomic_energies_from_composite_plan ingestion Prefetching, record validation and OMat24 ingestion
_CAPABILITY_STRUCTURE_ALIASES capabilities Available labels, training options and batch sizing
dynamic_architecture_search_space model_selection Architecture options, parameter counts and in-memory graphs
scatter_mean reductions Segment reductions, weights and robust losses
_dimensional_stress_components stress_targets Dimensional stress components and spectral controls
[backbone] Euclidean symmetry and atomic messages
ModelConfig configuration Model parameters, parity, interaction depth and optional response channels
_build_st_basis tensor_bases Cartesian traceless bases and element embeddings
CosineCutoff radial_filters Smooth cutoffs, radial basis functions and bounded feature maps
FastEquivariantBlock legacy_block Rotation-equivariant update for earlier checkpoints
FastEquivariantBlockO3 interaction Polar and axial messages, tensor contractions and invariant gates
FastEquivariantCore propagation Graph propagation, periodic shifts and feature-wise linear modulation
_l1_core readout Atomic readouts, fourth-order elastic harmonics and charge per atom
[geometry] Periodicity and physics sockets
SOCKET_ACTIVE geometry Periodic subspaces, invariant measures and cell projectors
BackboneState state Shared node tensors, directed edges and bond features
ControlSpec registry Socket specifications, dependencies and the total energy
_elastic_cartesian elasticity Elastic stiffness, spin exchange and shared tensor contractions
PESCoreSocket energy_sockets Energy, electrostatics, dispersion, elasticity and static response
[response] Optical response and physical observables
_OPTICAL_GAP_FLOOR electronic_prior Transition thresholds, electronic priors and continuum poles
_optical_local_frame residues Tensor residues, symmetry and ionic polarizability
_retarded_threshold causal_response Retarded kernels, frequency products and optical vertices
UniversalOpticalKernel optical_kernel Linear response, excitons and second-harmonic generation
_SPECTRAL_CHANNEL_SETTINGS objectives Spectral integration, line shapes and comparison of complex tensors
LinearOpticsRPASocket response_sockets Optical, magnetic and electron–phonon interfaces
[orbitals] Orbital couplings and Bloch spectra
_ORBITAL_CHOICES angular_couplings Orbital labels, real Clebsch–Gordan coefficients and array operations
_BAND_RADIAL_SIZE hopping Radial tables, local environments and real-space matrix elements
_OrbitalSupport bloch_frames Orbital support, Bloch transformations and eigensystem derivatives
_cpu_inner_teams eigensolvers Metric factorization and precision control for the Bloch problem
_band_project populations Band projections, occupations and paths through reciprocal space
[transitions] Electronic transitions and optical matrix elements
BandInlineContext band_edges Band edges, transition amplitudes and optical derivatives
_ipa_as_residues transition_sums Transition sums and spectral integration grids
CollectiveOpticalResidues collective_residues Collective transition modes and oscillator strengths
_ipa_mesh_key quadrature Mesh symmetry, interpolation and local band expansions
_FermiMoments thermal_response Fermi occupations and temperature-dependent nonlinear response
FrozenOpticalTransitions frozen_transitions Transition archives, interpolation and orbital frames
_PairFrameMap pair_frames Pair frames and indexed transition matrices
[screening] Screening and the optical baseline
_orbital_local_clouds local_fields Local charge distributions and orbital mixing
_PairCellGalerkin interaction_metrics Cell integrals, multipoles and screened interaction metrics
ScreenedPairOperator electron_hole_pairs Screened pair operators and electron–hole transitions
_eh_read_variational excitons Variational excitations, spectral weights and retarded response
compile_optical_basis optical_basis Basis compilation, optical packets and integration cells
BandOpticalBaselineSolver baseline Optical spectra from the band Hamiltonian
_IPA_MODES coupling_modes Spectral mixing, screening and derivatives of the optical baseline
_BandGradGate inline_bands Differentiable band calculations and optical mixing
[hamiltonian] Projected operators and lattice dynamics
_restrict_projected_blocks projected_blocks Orbital subspaces and projected matrix elements
ProjectedBandOperator band_operators Projected and multipole band operators
BandHamiltonianSocket band_socket Electronic Hamiltonian, overlap, spin and requested band outputs
_phonon_image_graph supercells Commensurate images, supercells and displacement patterns
_CoupledCurvature force_constants Energy curvature, force constants and dynamical matrices
ExactADSupercellEngine differentiation Supercell force constants from automatic differentiation
[scattering] Phonons and electron–phonon coupling
_mlx_epc_readout_guard polar_response Band derivatives, polar fields and mode conventions
_epc_fixed_metric_projection strain Metric projection, elastic relaxation and internal strain
_epc_incidence_layout short_range Three-centre derivatives, local scattering and basis motion
_epc_image_fold image_sums Periodic folding, displaced bonds and phonon messages
_phonon_embedding phonon_mesh Primitive meshes, dynamical matrices and cached modes
_epc_plan scattering_plan Scattering grids, acoustic sum rules and phonon frequencies
_epc_contract scattering_matrix Electron–phonon matrix elements, linewidths and spectral weights
_WINDOW_INPUTS transport Bloch windows, band derivatives and transport factors
QuantumWindowEngine quantum_window Joint electronic and vibrational calculations
[energy] Coupled energy, forces and fields
build_default_socket_registry potential Socket registration, atomic energies and response adapters
_batch_num_graphs derivatives Electric fields, differentiable geometry, forces and stresses
_smooth_stability_shift electrostatics Coulomb kernels, constrained charges and numerical stability
SelfConsistentPolarization polarization Induced dipoles and self-consistent polarization
_D4_REFERENCE_DATA dispersion_data Embedded reference coefficients for D4 dispersion
_d4_builtin dispersion Molecular and periodic dispersion energies
_SPIN_SITE_SMOOTHING magnetism Exchange, anisotropy and spin–orbit interactions
DualLayerFieldModel field_model Electric response and energy derivatives in the two-layer model
_checkpoint_safe checkpoints Checkpoint loading, configuration migration and parameter transfer
MixedGranularityE3GNN coupled_model Charge and spin feedback, the total energy and its derivatives
[mlx] Apple MLX execution and portable export
mx runtime MLX availability, device capabilities and numerical primitives
_mlx_curvature_map linear_algebra Curvature, array indexing and differentiable linear algebra
_MLXGraphInputs graph_inputs Atomic graphs, spin pairs and static model specifications
_MLXCtx propagation MLX message passing and local energy evaluation
_mlx_metric_images electrostatics Periodic images, electrostatic solvers and spin conditioning
_mlx_elastic_forward response Elastic, optical and spectral observables
_mlx_mixed_terms energy Coupled energy terms, augmented inputs and dispersion
_MLXEvaluation evaluation Evaluation of observables and their derivatives
_MLXBridgeFunction pullback Vector–Jacobian products and the PyTorch gradient interface
MLXEngine engine Engine binding, execution and parameter synchronization
_PortableBlock torchscript TorchScript ground-state blocks and SevenNet export
[training] Optimization and model selection
TrainConfig configuration Training parameters and validation metrics
_expanded_property_weight losses Weighted objectives, moment fitting and tensor losses
AutoSearchConfig search_space Search parameters, sampling and Bayesian updates
AutoSearchEngine search Model selection and optimization trials
_FORCE_KINDS force_weights Force strata, observation masks and class weights
_elastic_cg elastic_systems Linear solves and relaxation constraints for elastic targets
_elastic_training_term elastic_losses Elastic objectives and mechanical validation
_huber_elements optical_losses Energy gaps, absorption, optical objectives and validation
[quantum_training] Fitting electronic and vibrational observables
_orbital_block band_models Orbital initialization, basis selection and band fitting
_quantum_first_trial lattice_models Electronic fitting and harmonic force constants
_moment_response_design moments Moment constraints and fitting of phonon spectra
_dynamical_training_term phonon_losses Dynamical matrices, band dispersion and spectral objectives
_EPCStretchChart vertex_fit Scattering amplitudes and coupling to lattice distortions
_signed_sectors symmetry_sectors Symmetry-resolved fitting and band ensembles
OpticalMeshAudit integration Symmetry stars, optical integration rules and error estimates
_orbital_couplings dispersion Orbital parameters, band dispersion and quantum losses
_transition_observation transitions Optical supervision, diagnostics and grid preparation
[execution] Training, evaluation and physical tests
_ParameterEMA training_entry Parameter averaging, training entry points and checkpoint weights
_FixedGraphBatchSampler sampling Grouped batches and composite dataset sampling
_train_dual_layer_impl training_loop Training epochs, loss assembly, gradients and validation
_coerce_config_bool loading Configuration parsing and inference models
evaluate_checkpoint evaluation Checkpoint evaluation and error aggregation
_load_regression_suite self_tests Symmetry checks, derivatives and the regression entry point
[desktop] Desktop applications and optical archives
_rounded_polygon_points widgets Desktop controls and model settings
_OPTICAL_EXPORT_GROUPS optical_export Export options and optical reference states
_LocalizedOpticalGrid optical_grid Momentum grids, optical metadata and import
TkDynamicSocketPanel tk_controls Tkinter socket controls
App tk_application Tkinter training and evaluation application
ParameterInfo parameters Parameter descriptions and default values
GUI_DEFAULTS validation Numeric bounds, option dependencies and interface validation
ScrollSafeComboBox qt_controls PyQt6 controls and dynamic socket panels
ModernE3MUGui qt_application PyQt6 training, monitoring and evaluation application
[interfaces] Two-dimensional materials and public entry points
_M2D_FORMAT sheet_options Sheet observables, training stages and symmetry presets
Mixed2DArchive sheet_data Two-dimensional reference archives and graph construction
_m2d_dtype sheet_training Training and evaluation on mixed sheet data
_m2d_input_structure prediction Structure inputs and prediction output
_add_optical_train_arguments arguments Command-line options for optical and mechanical response
DatasetManifest manifest Dataset metadata and record selection
DatasetAdapter adapters Structure readers and dataset conversion
SocketRouter routing Target selection, dependencies and compatibility checks
SocketFieldSpec sessions Shared controls and interface state
_build_cli_parser cli Command parser and program entry point
"""


@dataclass(frozen=True)
class Part:
    folder: str
    topic: str
    file: str
    title: str
    first: int
    last: int
    symbols: tuple[tuple[str, int], ...]

    @property
    def path(self) -> str:
        return f"{self.folder}/{self.file}"


def name_of(node: ast.stmt) -> str | None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        target = node.targets[0] if isinstance(node, ast.Assign) else node.target
        if isinstance(target, ast.Name):
            return target.id
    return None


def partition(source: bytes, lines: list[bytes]) -> list[Part]:
    nodes = ast.parse(source, filename=SOURCE.name).body
    anchors = defaultdict(list)
    for index, node in enumerate(nodes):
        anchors[name_of(node)].append(index)

    cuts = []
    group, number = 0, 0
    for row in LAYOUT.strip().splitlines():
        if row.startswith("["):
            group += 1
            number = 0
            directory, topic = row[1:].split("] ")
            folder = f"{group:02d}_{directory}"
            continue
        anchor, stem, title = row.split(" ", 2)
        number += 1
        matches = [0] if anchor == "START" else anchors[anchor]
        if len(matches) != 1:
            raise ValueError(f"Expected one top-level definition for {anchor}, found {len(matches)}")
        idx = matches[0]
        if cuts and idx <= cuts[-1][0]:
            raise ValueError(f"Unexpected source order at {anchor}")
        line = 1 if idx == 0 else nodes[idx - 1].end_lineno + 1
        # The separating whitespace, comments and decorators belong to the next definition.
        cuts.append((idx, line, folder, topic, f"{number:02d}_{stem}.py", title))

    parts = []
    for i, (idx, line, folder, topic, file, title) in enumerate(cuts):
        stop, after = cuts[i + 1][:2] if i + 1 < len(cuts) else (len(nodes), len(lines) + 1)
        symbols = []
        for node in nodes[idx:stop]:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.append((node.name, node.lineno))
                if isinstance(node, ast.ClassDef):
                    symbols.extend(
                        (node.name + "." + method.name, method.lineno)
                        for method in node.body
                        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                    )
        parts.append(Part(folder, topic, file, title, line, after - 1, tuple(symbols)))
    return parts


ROUTES = [
    ("From a structure to atomic features", [
        ("Build the graph", "AtomicData.from_config"),
        ("Propagate messages", "FastEquivariantCoreO3.forward"),
        ("Update tensor channels", "FastEquivariantBlockO3.forward"),
        ("Assemble the shared state", "build_backbone_state"),
    ]),
    ("From charge and spin to force", [
        ("Solve the charges", "DifferentiableQEq"),
        ("Evaluate magnetic exchange", "_spin_exchange"),
        ("Compute spin alignment", "MixedGranularityE3GNN._spin_condition"),
        ("Update the coupled model", "MixedGranularityE3GNN.forward"),
        ("Add the energy terms", "_hamiltonian_energy"),
        ("Differentiate the energy", "_conservative_geometry_derivatives"),
    ]),
    ("From strain to stiffness", [
        ("Resolve periodic directions", "PeriodicGeometry"),
        ("Form the fourth-order harmonic", "_l1_rank4_elasticity"),
        ("Construct the elastic tensor", "ElasticTensorKernel"),
    ]),
    ("From electronic transitions to spectra", [
        ("Set transition thresholds", "UnifiedElectronicPrior"),
        ("Construct optical poles", "ScaleInvariantPoleBank"),
        ("Evaluate the optical response", "UniversalOpticalKernel"),
        ("Resolve collective transitions", "CollectiveOpticalResidues"),
    ]),
    ("From orbitals to phonon scattering", [
        ("Couple angular channels", "_orbital_cg"),
        ("Build the Hamiltonian", "BandHamiltonianSocket"),
        ("Differentiate a supercell", "ExactADSupercellEngine"),
        ("Form the dynamical matrix", "CoupledForceConstants.dynamical_matrix"),
        ("Couple electrons and phonons", "ElectronPhononSocket"),
    ]),
    ("From a dataset to an evaluated checkpoint", [
        ("Inspect input labels", "DatasetAdapter"),
        ("Select observables", "SocketRouter"),
        ("Read training options", "TrainConfig"),
        ("Fit parameters", "_train_dual_layer_impl"),
        ("Evaluate predictions", "evaluate_checkpoint"),
    ]),
    ("Execution and numerical tests", [
        ("Parse commands", "_build_cli_parser"),
        ("Select the device", "resolve_device"),
        ("Run MLX", "MLXEngine"),
        ("Return gradients", "_MLXBridgeFunction"),
        ("Export a ground model", "E3MUAsSevenNetTorchScriptModelO3"),
        ("Run physical checks", "run_physics_self_tests"),
    ]),
]
GUIDE = ROOT / "docs/SOURCE_MAP.md"
TREE_HEADING = "## Kernel directory tree"
CREDIT = "**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**"


def encode(rows: list[str]) -> bytes:
    return ("\n".join(rows).rstrip() + "\n").encode()


def line_range(p: Part) -> str:
    return f"{p.first}–{p.last}"


def local_index(chapter: list[Part]) -> bytes:
    rows = [
        "# " + chapter[0].topic, "", CREDIT, "",
        "[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · "
        "[Single-file source](../../E3_miu_GNN.py)", "",
        "The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.", "",
        "| Source | Original lines | Contents |", "| --- | ---: | --- |",
    ]
    for part in chapter:
        rows.append(f"| [`{part.file}`]({part.file}) | {line_range(part)} | {part.title} |")
    for part in chapter:
        if not part.symbols:
            continue
        rows += ["", f"## {part.title}", "", "<details>",
                 f"<summary>Definitions in {part.file}</summary>", "",
                 "| Function, class or method | Original line |", "| --- | ---: |"]
        for name, line in part.symbols:
            rows.append(f"| [`{name}`]({part.file}#L{line - part.first + 1}) | {line} |")
        rows += ["", "</details>"]
    return encode(rows)


def main_index(chapters: dict[str, list[Part]], total: int) -> bytes:
    symbols = {key: f"{p.path}#L{n - p.first + 1}" for parts in chapters.values()
               for p in parts for key, n in p.symbols}
    rows = [
        "# Kernel source by physical process", "", CREDIT, "",
        "The [single-file implementation](../E3_miu_GNN.py) runs the model. "
        "This directory presents the same source in smaller files for reading on GitHub. "
        "The numbered folders follow the original source order.", "",
        "[Repository tree and full file index](../docs/SOURCE_MAP.md) · "
        "[Model architecture](../docs/ARCHITECTURE.md) · "
        "[Equivariance and mixed-granularity coupling](../docs/WHY_E3_MIU_GNN.md)", "",
        "## Reading paths", "",
        "Each link opens a function, class or method at its definition.",
    ]
    for heading, steps in ROUTES:
        rows += ["", f"**{heading}**", "",
                 " → ".join(f"[{label}]({symbols[key]})" for label, key in steps)]
    rows += ["", "## Source order", "",
             "Open a topic for its file list and index of functions, classes and methods.", "",
             "| Topic | Original lines | Files |", "| --- | ---: | ---: |"]
    for folder, parts in chapters.items():
        rows.append(f"| [{parts[0].topic}]({folder}/README.md) | "
                    f"{parts[0].first}–{parts[-1].last} | {len(parts)} |")
    rows += ["", "## Source correspondence", "",
             f"The files preserve all {total:,} lines, including comments and decorators. "
             "The program loads `E3_miu_GNN.py` from the repository root. "
             "The individual excerpts share imports and definitions in that file.", "",
             "After a source change, run `python3 tools/split_kernel.py --write` from the repository root. "
             "The command `python3 tools/split_kernel.py --check` compares the assembled bytes and verifies the indexes."]
    return encode(rows)


def guide_tree(chapters: dict[str, list[Part]]) -> bytes:
    content = GUIDE.read_text(encoding="utf-8")
    if TREE_HEADING not in content:
        raise ValueError(f"Missing {TREE_HEADING} in {GUIDE.name}")
    rows = [
        content.split(TREE_HEADING, 1)[0].rstrip(), "", TREE_HEADING, "",
        "The [kernel index](../kernel/README.md) follows physical dependencies. "
        "The tree below follows source order. Open any topic to locate a definition or method. "
        "The line numbers refer to the [complete kernel](../E3_miu_GNN.py).",
    ]
    for folder, parts in chapters.items():
        rows += ["", f"### {parts[0].topic}", "",
                 f"[`kernel/{folder}/`](../kernel/{folder}/README.md)", "",
                 "| File | Original lines | Implementation |", "| --- | ---: | --- |"]
        for p in parts:
            rows.append(f"| [`{p.file}`](../kernel/{p.path}) | {line_range(p)} | {p.title} |")
    return encode(rows)


def build(write: bool) -> None:
    source = SOURCE.read_bytes()
    lines = source.splitlines(keepends=True)
    parts = partition(source, lines)
    expected = {}
    chapters = defaultdict(list)
    for part in parts:
        data = b"".join(lines[part.first - 1:part.last])
        compile(data, part.path, "exec", dont_inherit=True)
        if DEST / part.path in expected:
            raise ValueError(f"Duplicate path {part.path}")
        expected[DEST / part.path] = data
        chapters[part.folder].append(part)

    if b"".join(expected.values()) != source:
        raise ValueError("Inconsistent source boundaries")
    for folder, chapter in chapters.items():
        expected[DEST / folder / "README.md"] = local_index(chapter)
    expected[DEST / "README.md"] = main_index(chapters, len(lines))
    expected[GUIDE] = guide_tree(chapters)
    extra = {p for p in DEST.rglob("*") if p.suffix in {".md", ".py"}} - expected.keys()
    if extra:
        raise ValueError("Unexpected files in kernel directory: " + ", ".join(map(str, sorted(extra))))
    changed = []
    for path, data in expected.items():
        if path.exists() and path.read_bytes() == data:
            continue
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        else:
            changed.append(str(path.relative_to(ROOT)))
    if changed:
        raise SystemExit("Out of date: " + ", ".join(changed))
    joined = b"".join(p.read_bytes() for p in sorted(DEST.glob("*/*.py")))
    if joined != SOURCE.read_bytes():
        raise ValueError("The ordered source files differ from E3_miu_GNN.py")
    print(f"{len(parts)} files, {len(chapters)} topics, {len(lines)} lines, "
          f"{sum(len(p.symbols) for p in parts)} definitions")
    print(f"SHA-256 {hashlib.sha256(joined).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Rebuild the excerpts and navigation")
    group.add_argument("--check", action="store_true", help="Check the excerpts and navigation (default)")
    build(parser.parse_args().write)
