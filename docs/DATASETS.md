# Atomic datasets, physical units and label coverage

**Yufeng Zhan and Guohua Hu**

A structure can have an energy and forces from one calculation, an optical spectrum from another, and no magnetic measurements. The [dataset adapters](../kernel/17_interfaces/07_adapters.py) carry the structure, physical inputs, source metadata and observed targets into a common graph. Each mask specifies which values contribute to training.

![Structures, energy references, observed properties and training scores pass through separate steps.](assets/proposal/multisource-0d-3d-contract.png)

*From archives to evaluation.* The horizontal bars represent the energy references of different sources. Filled squares mark observed labels. The two score distributions illustrate threshold selection on training data. The held-out calculation uses that threshold unchanged.

## Storage and units

| Reader | Format | Fields and conventions |
| --- | --- | --- |
| [Canonical HDF5](../kernel/01_foundations/06_hdf5.py) | `e3mu-hdf5-v1` | `structures/atom_ptr` delimits atom rows. The `labels/`, `masks/` and `metadata/` groups hold measurements, availability and provenance. |
| [Composite HDF5](../kernel/02_archives/README.md) | `e3mu-composite-hdf5-v1` | The archive combines a response collection with packed OMat24 structures, selection indices and atomic references. |
| [Sheet archives](../kernel/17_interfaces/02_sheet_data.py) | `Mixed2DArchive` | Ground-state data and optional response data share sample identifiers. The companion reader checks the `mixed-2d-response-v1` schema. |
| [Extended XYZ](../kernel/01_foundations/04_graphs.py) | `.xyz`, `.extxyz` and gzip variants | `DatasetKeys` maps energy, forces, fields and other targets to the names used in the file. |
| [ASE trajectories](../kernel/17_interfaces/07_adapters.py#L96) | `.traj` | The reader uses stored single-point results, atom arrays and frame metadata. A parent identifier can group related frames. |
| [Parquet](../kernel/17_interfaces/07_adapters.py#L128) | `.parquet` | The reader recognizes OMat24 columns. Other trajectories require the metadata field `kai2_units=ase-eV-A-tensile` and a group, parent or material identifier. |

The [unit table](../kernel/01_foundations/05_schema.py) uses eV for energies, Å for positions and eV Å⁻¹ for forces. Bulk stress follows the tensile convention of the Atomic Simulation Environment (ASE). Convert the sign and units of compressive pressure data before writing the Parquet metadata. The topology cache stores neighbour indices and lattice shifts separately from target values.

## Neo collections

The [Neo dataset card](https://huggingface.co/datasets/FonaTech/E3-miu-GNN) reports the following counts for its July 2026 revision. Tiny and Small are nested subsets of Standard. The composite collections add OMat24 structures to a specified response collection.

| Tier | Schema | Embedded Neo response | OMat24 foundation | Total structures | Total atoms | Reported size |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | canonical | 5,780 | 0 | 5,780 | 394,755 | 20.01 MiB |
| Small | canonical | 16,703 | 0 | 16,703 | 1,069,318 | 51.22 MiB |
| Standard | canonical | 46,414 | 0 | 46,414 | 2,316,736 | 129.68 MB |
| SE | composite | Standard: 46,414 | 559,279 | 605,693 | 12,767,209 | 741.20 MB |
| Large | canonical | 613,267 | 0 | 613,267 | 17,760,024 | 1.31 GB |
| Plus | composite | Large: 613,267 | 25,206,004 | 25,819,271 | 488,227,614 | 41.06 GB |
| Max | composite | Large: 613,267 | 100,670,282 | 101,283,549 | 1,899,323,661 | 138.04 GB |

The [published Tiny file](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/RELEASE_MANIFEST.json) contains 5,780 structures. A [separate snapshot](../datasets/README.md) with the same filename contains 5,575 structures and has a different checksum. The [distribution notice](../NOTICE.md) records the terms for the source collections. The software distribution contains the dataset readers and the numerical tests.

### Observations by target

The [label coverage table](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/viewer/label_coverage/train) counts structures with an active target mask. Properties listed together have the same counts. The dataset card lists the joint stress and spin counts. Each structure contributes once, irrespective of the number of atoms in its cell.

| Target family | Tiny | Small | Standard | Large |
| --- | ---: | ---: | ---: | ---: |
| Energy and forces | 1,912 | 8,131 | 22,761 | 505,736 |
| Cauchy stress | 2,024 | 8,243 | 22,873 | 505,848 |
| Field and total charge | 3,768 | 8,472 | 23,553 | 107,431 |
| Dipole | 3,145 | 7,810 | 22,891 | 106,769 |
| Charges and atomic dipoles | 2,011 | 4,844 | 18,130 | 101,993 |
| Molecular/atomic polarizability and C6 | 302 | 406 | 4,060 | 43,430 |
| Born effective charge | 623 | 662 | 662 | 662 |
| Clamped-ion piezoelectric tensor | 112 | 112 | 112 | 112 |
| Spins and magnetic moments | 1,074 | 4,320 | 12,100 | 73,029 |
| Effective spin field | 100 | 100 | 100 | 100 |
| Stress + spins | 974 | 4,220 | 12,000 | 72,929 |
| Paired magnetoelastic stress | 0 | 0 | 0 | 0 |
| Paired WALoss matrices | 0 | 0 | 0 | 0 |

![Structure counts and fractions of structures with each observed target across the four canonical Neo collections.](assets/generated/dataset-tiers.png)

*Structure counts and response coverage.* Standard and Large each contain 662 structures with Born effective charges. These structures account for 1.43% of Standard and 0.108% of Large. The [coverage calculation](REPRODUCIBILITY.md#structure-counts-and-label-coverage) uses each collection’s own structure count as the denominator.

## Mechanical and electromagnetic targets

In the following tables `G` counts structures and `N` counts atoms across those structures. A sheet uses the area of its two periodic lattice vectors. A wire uses the length of its single periodic vector.

| Canonical label | Shape | Unit |
| --- | --- | --- |
| `energy`, `forces` | `(G,)`, `(N, 3)` | eV, eV Å⁻¹ |
| `stress` | `(G, 3, 3)` | eV Å⁻³ |
| `stress_sheet`, `stiffness_sheet` | `(G, 3, 3)` each | N m⁻¹ |
| `stress_wire` | `(G, 3, 3)` | eV Å⁻¹ |
| `binding_energy_areal` | `(G,)` | meV Å⁻² |
| `total_charge`, `field` | `(G,)`, `(G, 3)` | Elementary charges, V Å⁻¹ |
| `spins`, `magnetic_moments` | `(N, 3)` each | Dimensionless, Bohr magnetons |
| `effective_field` | `(N, 3)` | eV per unit spin |
| `bec` | `(N, 3, 3)` | Elementary charges |

## Spectra and electronic response

A canonical optical channel requires a target array, a mask and a matching energy grid. For example, the screened linear response uses `labels/rpa_spectrum`, `masks/rpa_spectrum` and `grids/rpa_energy`. The [grid reader](../kernel/01_foundations/06_hdf5.py#L453) checks that the grid is finite, nonnegative and strictly increasing. Each channel may use its own number `F` of energies in eV.

| Label | Shape | Interpretation |
| --- | --- | --- |
| `band_gap`, `ipa_band_gap` | `(G,)` | Electronic gap and the gap used for independent-particle spectra |
| `direct_gap_ev`, `qp_direct_gap_ev`, `exciton_binding` | `(G,)` | Direct transition energy, quasiparticle transition energy and exciton binding energy |
| `static_polarizability_reduced`, `ionic_polarizability_reduced`, `relaxed_polarizability_reduced` | `(G, 3, 3)` | Electronic, ionic and relaxed polarizabilities per periodic measure |
| `ipa_spectrum`, `rpa_spectrum`, `bse_spectrum` | `(G, F, 3, 3, 2)` | Independent-particle, screened and excitonic linear spectra |
| `shg_spectrum` | `(G, F, 3, 3, 3, 2)` | Second-harmonic response |

The last index of each spectrum gives the real and imaginary parts. Record any instrumental broadening with the measurement. The [optical model](OPTICAL_RESPONSE.md) uses that width when comparing a calculated spectrum with an observation.

## Electronic bands and electron–phonon coupling

The [quantum reader](../kernel/01_foundations/07_quantum_records.py#L59) accepts dense and structure-specific arrays. The row pointers `k_ptr`, `q_ptr` and `block_ptr` distinguish electronic wave vectors, phonon wave vectors and orbital blocks. The [output conventions](INTERFACES.md#electronic-bands-phonons-and-scattering) specify the order of band indices.

| HDF5 dataset | Training name | Physical quantity |
| --- | --- | --- |
| `electronic/H_realspace`, `electronic/S_realspace` | `hamiltonian_realspace_ev`, `overlap_realspace` | Hamiltonian in eV and dimensionless overlap in a common orbital basis |
| `electronic/eigenvalues` | `band_eigenvalues_ev` | Band energies in eV on the supplied wave vectors |
| `electronic/band_gap_ev`, `electronic/direct_gap_ev` | `band_gap_ev`, `band_direct_gap_ev` | Fundamental and direct band gaps |
| `epc/phonon_freq_mev` | `phonon_freq_mev` | Mode energies in meV at each phonon wave vector |
| `epc/g_mnnu` or `epc/g_mnnu_sq` | `epc_g_mev` | A coupling amplitude or its squared magnitude, with the corresponding unit declaration |
| `epc/linewidth_mev` | `electron_linewidth_mev` | Electronic linewidth in meV, optionally resolved by temperature |

Supply one representation of the electron–phonon matrix element for a given record. The [band and scattering guide](QUANTUM_BAND_AND_EPC.md) describes the orbital gauge, phase conventions and mass normalization. The fixed-size auxiliary pair `orbital_hamiltonian` and `orbital_eigenvectors` uses its own common basis.

## Partitioning related structures

Use a common `group_id` for related conformers, trajectory frames, field perturbations, strains and spin variants. Assign the entire group to one split. The [split routine](../kernel/02_archives/07_model_selection.py) checks for conflicting assignments. Independent validation requires distinct training and validation groups. The sheet reader can hold out structural prototypes with `mixed2d_prototype_holdout=True`.

The [alignment procedure](MULTISOURCE_AND_CALIBRATION.md) estimates source offsets and the metal threshold from the training rows. Retain the source identifier, energy reference, masks and split indices with each model evaluation.
