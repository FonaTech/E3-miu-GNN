# Structures, tensors and simulation interfaces

**Yufeng Zhan and Guohua Hu**

A calculation starts with a structure, its boundary conditions and the state of the applied fields. A checkpoint supplies its element table and the interaction model. The [Python example](API.md#calculate-an-energy-and-atomic-forces) and the [JSON task](../coupling/task_example.json) use the same four-site copper cluster.

## Structure and graph

[Configuration](../kernel/01_foundations/04_graphs.py#L79) describes one structure. [AtomicData.from_config](../kernel/01_foundations/04_graphs.py) builds a graph at the model cutoff. Batching concatenates atoms and records the structure to which each atom belongs. Below, `G` counts structures, `N` counts atoms and `P` counts magnetic pairs.

| Input | Shape | Physical convention |
| --- | --- | --- |
| `atomic_numbers` | `(N,)` | Atomic numbers present in the checkpoint's element table |
| `positions` | `(N, 3)` | Cartesian positions in Å |
| `cell` | `(3, 3)` | Lattice vectors as rows in Å |
| `pbc` | `(3,)` | Boolean flags along the three lattice vectors |
| `properties["total_charge"]` | Scalar | Total charge in elementary charges |
| `properties["field"]` | `(3,)` | Electric field in V Å⁻¹, a polar vector |
| `properties["spins"]` | `(N, 3)` | Dimensionless axial vectors, odd under time reversal |
| `properties["reference_spins"]` | `(N, 3)` | Reference state for differences in magnetic stress |

The graph stores periodic image shifts in Cartesian coordinates. A change of frame must transform these shifts with the cell. The [periodic tensor test](../tests/test_euclidean_symmetry.py) includes a bond that crosses a cell boundary.

The [archive schema](../kernel/01_foundations/05_schema.py) distinguishes physical inputs from target values. A missing force supplies no supervision. A measured zero force is an observation and contributes to the loss. The [dataset guide](DATASETS.md) describes how the readers preserve this distinction.

## Energy, mechanics and electromagnetic observables

The [model forward call](../kernel/11_energy/10_coupled_model.py#L516) accepts derivative flags and an active set of physics modules. The table describes the tensors for enabled calculations. Check the model configuration and requested observables before interpreting zero-filled output fields.

| Output | Shape | Unit or definition |
| --- | --- | --- |
| `energy` | `(G,)` | Total energy in eV |
| `forces` | `(N, 3)` | Negative position gradient in eV Å⁻¹ |
| `stress` | `(G, 3, 3)` | Volume-normalized tensile stress in eV Å⁻³ |
| `stress_sheet` | `(G, 3, 3)` | In-plane sheet stress in N m⁻¹ |
| `stress_wire` | `(G, 3, 3)` | Axial stress per repeat length in eV Å⁻¹ |
| `stiffness_sheet` | `(G, 3, 3)` | In-plane stiffness in N m⁻¹ |
| `binding_energy_areal` | `(G,)` | Binding energy per area in meV Å⁻² |
| `charges` | `(N,)` | Atomic charge in elementary charges |
| `dipole` | `(G, 3)` | Dipole in e Å |
| `polarizability` | `(G, 3, 3)` | Extensive polarizability, normally Å³ |
| `bec` | `(N, 3, 3)` | Born effective charge in elementary charges |
| `piezoelectric` | `(G, 3, 3, 3)` | Polarization component followed by the strain indices, in C m⁻² |
| `magnetoelastic_stress` | `(G, 3, 3)` | Stress difference between target and reference spins in eV Å⁻³ |
| `magnetic_moments` | `(N, 3)` | Magnetic moments in Bohr magnetons |
| `effective_field` | `(N, 3)` | Negative spin gradient in eV per unit spin |
| `Jij`, `DMIij` | `(P,)`, `(P, 3)` | Exchange and Dzyaloshinskii–Moriya coupling in eV, indexed by `spin_pair_index` |
| `Di` | `(N, 3, 3)` | Single-ion anisotropy in eV |

The [magnetic calculation](../kernel/11_energy/07_magnetism.py) reports pair and site coefficients separately. `J_effective` and `DMI_effective` average over pairs in each structure. `Di_effective` averages over sites. Charge and induced-dipole residuals appear as `qeq_residual` and `deq_residual`. The change between feedback steps appears as `coupling_residual`.

## Optical response

The `optics_grids` argument maps `ipa`, `rpa`, `bse` or `shg` to photon energy grids in eV. A bare independent-particle spectrum requires a model with the corresponding screening parameters. Each channel can have its own number `F` of sampled energies. The last dimension stores the real and imaginary parts in that order.

| Output | Shape | Quantity |
| --- | --- | --- |
| `static_polarizability_reduced` | `(G, 3, 3)` | Electronic response at fixed ionic positions |
| `ionic_polarizability_reduced`, `relaxed_polarizability_reduced` | `(G, 3, 3)` each | Ionic contribution and total relaxed response |
| `optical_prior_egap`, `optical_prior_exciton`, `optical_binding` | `(G,)` each | Gap, excitation and binding energies in eV |
| `optical_prior_metal` | `(G,)` | Probability of metallic behaviour |
| `ipa_spectrum` | `(G, F, 3, 3, 2)` | Independent-particle approximation |
| `rpa_spectrum` | `(G, F, 3, 3, 2)` | Screened random phase approximation |
| `bse_spectrum` | `(G, F, 3, 3, 2)` | Electron–hole response in the Bethe–Salpeter channel |
| `shg_spectrum` | `(G, F, 3, 3, 3, 2)` | Second-harmonic generation, with the output polarization index first |

The [optical kernel](../kernel/05_response/04_optical_kernel.py) reduces an extensive polarizability by the periodic measure. The resulting units are Å³ for molecules, Å² for wires and Å for sheets. The bulk response is dimensionless. The [optics guide](OPTICAL_RESPONSE.md) defines the frequency convention and static limit.

## Electronic bands, phonons and scattering

[Quantum prediction](../kernel/17_interfaces/04_prediction.py#L209) exports selected tensors with their units. The following shapes describe one structure after selecting bands and removing batch padding. `K` and `Q` count electronic and phonon wave vectors. `M` counts modes and `T` counts temperatures. The initial and final band sets may have different sizes.

| Output | Axes within one structure | Unit |
| --- | --- | --- |
| `H_realspace`, `S_realspace` | Translation block and orbital indices | eV and dimensionless |
| `eigenvalues_k` | `(K, bands)` | eV |
| `phonon_freq_mev` | `(Q, M)` | meV |
| `g_mnnu_sq` | `(K, Q, final, initial, M)` | eV² |
| `electron_linewidth` | `(K, initial)` or `(K, T, initial)` | meV |

The [scattering calculation](../kernel/10_scattering/07_scattering_matrix.py) returns squared coupling amplitudes. The [training metric](../kernel/13_training/01_configuration.py#L290) `epc_g_mev` compares coupling magnitudes in meV. A squared matrix element and a magnitude have different units.

## Calculators, export and desktop interfaces

The [ASE calculator](../e3mu/calculator.py) reports stress in the six-component order `xx, yy, zz, yz, xz, xy`. The [JSON result](../coupling/prediction_result.schema.json) includes units alongside the selected properties. The [SevenNet export](../e3mu/api.py#L437) serializes the ground-state energy and forces as a TorchScript model.

```bash
python3 E3_miu_GNN.py gui
python3 E3_miu_GNN.py gui-tk
```

The [PyQt6](../kernel/16_desktop/09_qt_application.py) and [Tkinter](../kernel/16_desktop/04_tk_controls.py) interfaces use the [same controller](../kernel/17_interfaces/09_sessions.py). The [dataset adapters](../kernel/17_interfaces/07_adapters.py) identify available fields. The [socket router](../kernel/17_interfaces/08_routing.py) combines these fields with the selected training mode and installed numerical packages.
