# Atomic datasets, physical units and label coverage

**Yufeng Zhan and Guohua Hu**

An energy measurement constrains a potential at one geometry, while a force measurement constrains its local slope. A Born effective charge links that slope to an applied electric field. Combining the observations requires the atomic geometry, the electronic method and an explicit record of the derivatives supplied by each calculation.

The molecular row of Figure 1 illustrates two independent choices in assembling a dataset. The horizontal marker specifies the reference for the energy, while the filled squares identify the measured targets. Changing the reference at fixed composition leaves every force unchanged.

![Structures, energy references, observed properties and training scores pass through separate steps.](assets/proposal/multisource-0d-3d-contract.png)

*Figure 1. From physical archives to held-out evaluation.* The switches transmit observed targets to the loss. The vertical line on the right marks a single threshold fitted on training scores.

## Storage and units

Net charge, total energy and site charges have independent observation masks. The [dataset adapters](../kernel/17_interfaces/07_adapters.py) preserve that distinction by storing physical inputs and target weights separately on the graph. The [manifest](../kernel/17_interfaces/06_manifest.py) records the resulting label coverage, energy references, periodic dimensions and partition sizes. Table 1 links the supported storage formats to the conventions used to locate observations and identify related structures.

| Reader | Format | Fields and conventions |
| --- | --- | --- |
| [Canonical HDF5](../kernel/01_foundations/06_hdf5.py) | `e3mu-hdf5-v1` | `structures/atom_ptr` delimits atom rows. The `labels/`, `masks/` and `metadata/` groups hold measurements, availability and provenance. |
| [Composite HDF5](../kernel/02_archives/README.md) | `e3mu-composite-hdf5-v1` | The archive combines a response collection with packed OMat24 structures, selection indices and atomic references. |
| [Sheet archives](../kernel/17_interfaces/02_sheet_data.py) | `Mixed2DArchive` | Ground-state data and optional response data share sample identifiers. The companion reader checks the `mixed-2d-response-v1` schema. |
| [Extended XYZ](../kernel/01_foundations/04_graphs.py) | `.xyz`, `.extxyz` and gzip variants | `DatasetKeys` maps energy, forces, fields and other targets to the names used in the file. |
| [ASE trajectories](../kernel/17_interfaces/07_adapters.py#L96) | `.traj` | The reader uses stored single-point results, atom arrays and frame metadata. A parent identifier can group related frames. |
| [Parquet](../kernel/17_interfaces/07_adapters.py#L128) | `.parquet` | The adapter recognizes OMat24 columns. Other trajectories require the metadata field `kai2_units=ase-eV-A-tensile` and a group, parent or material identifier. |

*Table 1. Storage formats.* HDF5 denotes Hierarchical Data Format version 5. ASE denotes the Atomic Simulation Environment. The companion archive joins an optical calculation to its ground-state structure.

The [unit registry](../kernel/01_foundations/05_schema.py#L158-L206) uses electronvolts (eV) for energy, ångströms (Å) for distances and eV Å⁻¹ for forces. A positive normal stress denotes tension in ASE, so a compression-positive pressure requires a change of sign during conversion. A stress that already represents force per area needs no further volume division.

For each source, record the electronic method, stress units, sign convention and conversion factor. The stress tensor has the same shape in kilobar and eV Å⁻³.

## Source families and physical observations

The [Neo processing record](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/main/SOURCES_AND_PROCESSING.md) traces the canonical collections to independent electronic-structure calculations. Table 2 separates the quantities retained for each source from the grouping assumptions that govern their joint use.

| Source | Observation and conversion | Consequence for a pooled fit |
| --- | --- | --- |
| Materials Project trajectories (MPtrj) | Energies with MP2020 corrections, atomic forces, periodic stress and site moments | The canonical mixed collection uses this common energy and force reference. Frames from one material share a group. |
| JARVIS density functional perturbation theory (DFPT) | Stress, Born effective charges and clamped-ion piezoelectric tensors from the same calculation | A joint label links strain and electric response at one geometry. The original absolute energy stays separate. |
| QM7-X | Molecular response, charge and dispersion. Source shards distinguish total, base and dispersion energies and forces. | Molecular conformers share a split. The mixed target masks retain the selected response properties. |
| SO3LR | DES15K, TorsionNet500 and SPICE dipeptides contribute molecular charge and dipole information. | Assign related geometries to their original molecular parent. |
| Self-consistent field neural network (SCFNN) water data | Periodic water boxes at zero and finite field, with dipoles and known neutral charge | Group field variants of the same geometry before splitting. |
| DeepSPIN nickel oxide | Nickel spin directions from virtual-site displacements, moments and effective fields | Preserve the original magnetic block across all variants. |
| Supplied Born effective charge (BEC) archive | Water, methylammonium lead iodide and water dimers | The mixed files retain the BEC tensors, neutral charge and zero field. The archive has separate redistribution restrictions. |
| Open Materials 2024 (OMat24) | Periodic energy, force and stress records from the ColabFit collections | The packed foundation has its own elemental references and material families. |

*Table 2. Sources in Neo.* DFPT denotes density functional perturbation theory and BEC denotes Born effective charge. A source shard may retain quantities that the mixture excludes from its energy loss.

A small measured moment and an absent magnetic measurement have distinct effects on a spin fit. In MPtrj, a moment of magnitude at least 0.05 Bohr magnetons defines a signed unit spin along the third axis. A smaller moment marks a nonmagnetic site within a labeled configuration, whereas a missing array leaves the entire configuration unlabeled. Noncollinear configurations sample the angular dependence of the interaction.

The DeepSPIN nickel oxide structures contain 32 physical atoms and 16 virtual sites. After periodic wrapping, dividing each nickel-to-virtual-site displacement by 0.4 Å gives the corresponding spin direction. Multiplying the virtual-site force by the same length gives the negative spin derivative in energy units. Each active nickel moment has a prescribed magnitude of 1.2737 Bohr magnetons.

The [DFPT conversion](../Datasets_Preparation.py#L1571-L1737) retains each ion's original Born effective charge tensor so that the acoustic sum residual remains measurable. The source checks compare the largest tensor component with 50 elementary charges and the largest component of the tensor sum with 0.5 elementary charges. Among the 120 calculations selected from this collection, 112 passed the checks and entered the response dataset. Subtracting the mean tensor over ions would remove precisely the discrepancy this check measures.

For the accepted stress records, a compressive-positive VASP value in kilobar acquires the factor −0.0006241509074460763 to give tensile-positive eV Å⁻³. The piezoelectric conversion expands the source columns `XX YY ZZ XY YZ ZX` into Cartesian strain indices without doubling shear components. Molecular atomic dipoles in elementary charge times bohr acquire a length factor of 0.529177210903. A dispersion coefficient in hartree times bohr⁶ also requires the energy conversion and the sixth power of the length factor.

## Canonical ragged HDF5

The root attribute `schema_version="e3mu-hdf5-v1"` identifies the canonical layout shared by the training and evaluation commands. For G structures containing N atoms in total, structure arrays have G rows and atom arrays have N rows. Concatenating the atoms of successive structures permits the number of sites to vary between cells.

```text
structures/atom_ptr         G + 1 integer offsets, from 0 to N
structures/atomic_numbers   N atomic numbers
structures/positions        N × 3 Cartesian coordinates
structures/cell             G × 3 × 3 lattice vectors as rows
structures/pbc              G × 3 boundary flags in lattice order
labels/<target>             G structure records or N packed atom records
masks/<target>              G flags for the ordinary Neo labels
weights/<target>            G optional per-structure weights for the target
metadata/group_id           G physical parents
metadata/sample_id          G distinct row identifiers
metadata/split              G assignments to train, val or test
metadata/source             G source identifiers
metadata/method_id          G electronic methods
metadata/energy_reference   G energy conventions, when supplied
```

For structure i, the entries `atom_ptr[i]` and `atom_ptr[i+1]` delimit a half-open interval in the packed atom arrays. The same interval selects the coordinates, forces, spins and atomic charge tensors of that structure. A structure-level force mask controls all force components in the interval. A measured zero contributes to the mean. The mask excludes inactive entries, including nonfinite values.

For an unweighted squared error, let Ωₜ contain the observed pairs of structure and component indices for target t. The component mean in Eq. (1) illustrates the denominator used when structure sizes vary.

```math
\mathcal L_t =
\frac{1}{\lvert\Omega_t\rvert}
\sum_{(i,c)\in\Omega_t}
\left(\widehat y_{itc}-y_{itc}\right)^2 .
\tag{1}
```

Two fully labeled structures with four and six atoms contribute 30 force components to the denominator. If only the larger structure has forces, its 18 components alone define the mean. Selecting observed entries before reduction avoids multiplying a nonfinite value by zero. The [training objective](TRAINING_AND_VALIDATION.md#mask-aware-objective) omits an empty observation set and extends this reduction to component masks, task weights and nonlinear penalties.

The [graph loader](../kernel/01_foundations/07_quantum_records.py#L1006-L1182) distinguishes conditioning variables from response targets. A supplied field, total charge, spin or reference spin can define the physical problem even without a regression weight. Record a known neutral charge explicitly when neutrality is part of the experimental design.

## Partitioning related structures

A parent identifier groups trajectory frames, conformers, field perturbations, spin variants and strained copies of one reference system. Assign every configuration of a given parent to the same partition. A separate `response_family_id` can identify the perturbation series used to estimate a derivative. The [stream planner](../kernel/01_foundations/06_hdf5.py#L469-L572) checks assigned splits against the group identifiers it receives. Resolve aliases before this check so that two names for one specimen share the same parent.

The [stable split](../kernel/01_foundations/05_schema.py#L371-L378) takes the first eight hexadecimal digits of the SHA-256 digest of the UTF-8 group identifier, then reduces the integer modulo 100. The default buckets are 0–79 for training, 80–89 for validation and 90–99 for testing. The buckets assign groups, so a long trajectory can change the fraction of individual structures in each partition.

The [preparation routine](../Datasets_Preparation.py#L192-L250) can move an entire group into training to include a species absent from that partition. Once each species appears in training, a held-out structure tests a combination of elements represented in the model. Measuring transfer to unseen elements requires a different partition and an explicit treatment of unsupported species.

A held-out geometry can also enter through another source, another cell setting or an equivalent supercell. Map the original identifiers in all contributing archives to canonical parents before fitting offsets, subsampling or estimating a classification threshold.

## Neo collections

The [Neo tier summary](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/viewer/tier_summary.parquet) reports the July 2026 collection sizes in Table 3. Each canonical file in `canonical/` follows the pattern `neo_<tier>_l1_l2_l3.h5` except for Standard, whose file is `neo_mixed_l1_l2_l3.h5`. Each composite total counts the embedded response collection once.

| Tier | Schema | Embedded Neo response | OMat24 foundation | Total structures | Total atoms | Reported size |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | canonical | 5,780 | 0 | 5,780 | 394,755 | 20.01 MiB |
| Small | canonical | 16,703 | 0 | 16,703 | 1,069,318 | 51.22 MiB |
| Standard | canonical | 46,414 | 0 | 46,414 | 2,316,736 | 129.68 MB |
| SE | composite | Standard: 46,414 | 559,279 | 605,693 | 12,767,209 | 741.20 MB |
| Large | canonical | 613,267 | 0 | 613,267 | 17,760,024 | 1.31 GB |
| Plus | composite | Large: 613,267 | 25,206,004 | 25,819,271 | 488,227,614 | 41.06 GB |
| Max | composite | Large: 613,267 | 100,670,282 | 101,283,549 | 1,899,323,661 | 138.04 GB |

*Table 3. Published structure counts, atom counts and file sizes.* The response portion of SE is Standard. Plus and Max each contain the full Large response collection. Reported units distinguish binary mebibytes (MiB) from decimal megabytes (MB) and gigabytes (GB).

The [coverage calculation](REPRODUCIBILITY.md#structure-counts-and-label-coverage) counts structures with an observation for each target. In Tiny, 1,912 structures carry energies and forces and 2,024 carry stresses. The difference comes from 112 structures with simultaneous stress, Born effective charge and piezoelectric measurements. These records connect mechanical and electrical response at fixed geometry.

### Sampling and split counts

The [tier builder](../Datasets_Preparation.py#L3099-L3429) stratifies on source, split, label family, element, chemical complexity and atom count. The published selection used seed 20260720 and source weights proportional to the square root of each source population. All rows from sources with at most 128 structures entered the selection. Other sources contributed at most two rows per group to Tiny and four to Small.

Tiny is nested within Small, and both are subsets of Standard. For a model trained on Standard, the shared group assignments identify the held-out subset of Tiny. Large follows a separate policy with longer trajectories. Table 4 gives the [partition sizes](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/RELEASE_MANIFEST.json) and the [distribution of periodic dimensions and elements](https://github.com/FonaTech/E3-miu-GNN/blob/1f690647205e914f655842ab8f727eb9ec908981/docs/DATASETS.md#L192-L211).

| Tier | Groups | Elements | Periodic structures | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tiny | 5,017 | 85 | 3,769 | 4,539 | 627 | 614 |
| Small | 13,246 | 85 | 11,859 | 13,319 | 1,698 | 1,686 |
| Standard | 28,445 | 85 | 28,284 | 37,192 | 4,541 | 4,681 |
| Large | 152,519 | 87 | 511,274 | 492,759 | 59,813 | 60,695 |

*Table 4. Canonical partitions.* The three partition columns count structures. Several structures can share a group, and each element can occur in many groups.

In [Neo Tiny](../datasets/README.md#observations-within-a-group), 127 water groups contain both finite-field and zero-field records. Grouping the observations keeps the dipole response of a given environment within one partition. The nickel oxide data illustrate a second consequence of this rule. Five groups of twenty configurations supply four training groups and one validation group for the effective field. The observation count for that derivative is therefore 80 in training and 20 in validation.

### Composite packed tiers

In `e3mu-composite-hdf5-v1`, the canonical root describes the response collection and a separate [selector](../kernel/02_archives/04_streams.py#L110-L245) indexes the OMat24 foundation. Counting only the intervals in `structures/atom_ptr` would omit 559,279 structures in SE.

```text
structures/   labels/   masks/   metadata/     embedded response records
selection/
    source_order                             original shard
    row_index                                materialised row
    source_row_index                         original Parquet row
    split_code                               0 train, 1 validation, 2 test
    atom_count                               structure size for batching
sources/omat24/packed/
    atom_ptr  atomic_numbers  positions  cell  pbc
    energy  forces  stress  stress_volume_normalized
    configuration_id  material_id  source_row_index
atomic_reference/                            foundation statistics
```

The [selector record](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/main/SOURCES_AND_PROCESSING.md) describes the 635 source shards from which the foundation structures were selected. The Max selection retains 100,670,282 configurations after [removing 154,252 repeated configuration identifiers](https://github.com/FonaTech/E3-miu-GNN/blob/1f690647205e914f655842ab8f727eb9ec908981/docs/DATASETS.md#L245-L258). Plus samples material families by hashing their identifiers with a selection probability of one quarter. SE takes a stratified sample with a target fraction of 1/180 of the Max selection. The packed archive stores both the double-precision records and their provenance, allowing training independently of the original Parquet directory.

The [curriculum](../kernel/02_archives/05_ingestion.py#L289-L313) assigns foundation rows to base fitting and response-labeled rows to response fitting, while joint fitting admits records from both components. The [training reader](../kernel/02_archives/04_streams.py#L659-L672) suppresses the embedded response energy during response and joint fitting while retaining the associated force and response labels. An evaluation that requests all observed labels can expose a broader set of quantities.

### Observations by target

The [label coverage table](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/viewer/label_coverage/train) counts structures with an active mask for each target. Two labels with equal counts in Table 5 can refer to different subsets of the same collection. To count structures suitable for a joint loss, take the intersection of the relevant masks.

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

*Table 5. Observed structures by target.* C6 is the pair dispersion coefficient. WALoss denotes the optional wavefunction alignment loss. A zero entry means the archive supplies no direct training observations for that quantity.

The 112 JARVIS records in each tier carry stress, Born effective charge and piezoelectric response together. An additional foundation stress on every OMat24 row gives 582,152 observed stresses in SE, 25,711,852 in Plus and 101,176,130 in Max.

The magnetoelastic stress is a difference between two spin states at fixed geometry, strain and electronic method. The mixed collections contain individual stresses and spin configurations. The 100 effective-field observations constrain the combined derivative of exchange, single-ion anisotropy and the Dzyaloshinskii–Moriya interaction. Resolving their coefficients requires independent variations of the spin directions.

The number of structures with Born effective charges stays at 662 between Standard and Large. In Figure 2 the first panel shows how much the population grows, and the second shows how this growth dilutes the response labels.

![Structure counts and fractions of structures with each observed target across the four canonical Neo collections.](assets/generated/dataset-tiers.png)

*Figure 2. Structure counts and response coverage in July 2026.* The vertical axis in a and the color scale in b are logarithmic. Each percentage uses the total for its own collection.

The [coverage calculation](REPRODUCIBILITY.md#structure-counts-and-label-coverage) gives fractions of 1.43% in Standard and 0.108% in Large. For uniform samples of 1,000 structures, the expected number with Born effective charges falls from 14.3 to 1.08. The [sampling procedure](MULTISOURCE_AND_CALIBRATION.md#allocation-within-a-batch) uses the masks directly to distribute sparse labels across batches.

### Dipole changes in periodic water

The [water calculations](https://zenodo.org/records/5521328) by Ang Gao and Richard C. Remsing include the same nuclear geometries at zero field and under an applied field. Subtracting the two cell dipoles isolates the electronic change at fixed nuclei. The [study of long-range electrostatics](https://doi.org/10.1038/s41467-022-29243-2) relates this change to the displacement of electronic charge centers.

A periodic dipole has several equivalent representations. Translating one unit of charge by a lattice vector shifts the dipole by one period in the corresponding reduced coordinate. In Figure 3b a zero-field coordinate of +0.464 moves past +0.5 and reappears at −0.491. The endpoints are separated by +0.045 along the short arc. The [reduced-coordinate construction](PAPER.md#paired-dipoles-in-periodic-water) applies this choice to each of the three lattice directions before converting back to Cartesian units.

![Reduced dipoles for two fields, a circular representation of the branch crossing, changes for all 127 pairs and the two interquartile ranges.](assets/generated/paired-water-response.png)

*Figure 3. Finite-field response of periodic water in Neo Tiny.* Each point in a and c represents two calculations with identical cell vectors, species and coordinates. Gold rings mark three crossings at each field. The circle in b represents one period. The bars in d span the central half of each distribution. Calculations by [Gao and Remsing](https://zenodo.org/records/5521328), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [analysis](assets/scripts/measure_water_response.py) pairs configurations and computes changes in cell dipole.

The [source populations](../datasets/README.md#source-populations) contain 460 zero-field and 674 finite-field records. Their intersection yields 127 pairs. Keeping both states of a pair in the same partition gives a held-out measurement of the change at a new geometry. The [paired calculation](REPRODUCIBILITY.md#finite-field-response-of-periodic-water) also tests invariance under independent choices of the dipole branch.

## Mechanical and electromagnetic targets

The [canonical shapes](../kernel/01_foundations/05_schema.py#L3-L69) in Table 6 distinguish atomic quantities from tensors attached to the whole cell. Two periodic vectors define the reference area of a sheet, whereas one defines the length of a wire. Enlarging the vacuum region changes the three-dimensional cell volume while preserving these two measures.

| Label | Shape | Unit |
| --- | --- | --- |
| `energy`, `energy_base`, `energy_dispersion` | `(G,)` each | eV per structure |
| `forces`, `forces_base`, `forces_dispersion` | `(N, 3)` each | eV Å⁻¹ |
| `stress`, `magnetoelastic_stress` | `(G, 3, 3)` each | eV Å⁻³ |
| `stress_sheet`, `stiffness_sheet` | `(G, 3, 3)` each | N m⁻¹ |
| `stress_wire` | `(G, 3, 3)` | eV Å⁻¹ |
| `binding_energy_areal` | `(G,)` | meV Å⁻² |
| `field`, `total_charge` | `(G, 3)`, `(G,)` | V Å⁻¹, e |
| `charges`, `atomic_dipoles`, `dipole` | `(N,)`, `(N, 3)`, `(G, 3)` | e, e Å, e Å |
| `polarizability`, `atomic_polarizability` | `(G, 3, 3)`, `(N, 3, 3)` | Å³ |
| `c6`, `bec` | `(N,)`, `(N, 3, 3)` | eV Å⁶, e |
| `piezoelectric` | `(G, 3, 3, 3)` | C m⁻² |
| `spins`, `reference_spins`, `magnetic_moments` | `(N, 3)` each | Dimensionless for spins, Bohr magnetons for moments |
| `effective_field`, `Di` | `(N, 3)`, `(N, 3, 3)` | eV per unit spin, eV |
| `J_effective`, `DMI_effective`, `Di_effective` | `(G,)`, `(G, 3)`, `(G, 3, 3)` | eV |

*Table 6. Physical labels.* G counts graphs and N counts their atoms. The symbol e denotes the elementary charge. The effective exchange and anisotropy labels describe a specified magnetic mapping. Their shapes differ from bond-resolved model outputs.

Only the in-plane components of the Cartesian sheet stress contribute to the mechanical loss. The equally sized sheet stiffness matrix acts on symmetric in-plane strains in Mandel coordinates, ordered as xx, yy and √2 xy. For a tilted sheet, provide the [orthonormal measurement axes](../kernel/01_foundations/04_graphs.py#L108-L190) in `metadata/stiffness_sheet_frame`, or declare `lattice` for lattice-based components. Rotating only the cell changes the meaning of a Cartesian stiffness label.

## Spectra and electronic response

For a screened linear spectrum, supply `labels/rpa_spectrum`, `masks/rpa_spectrum` and `grids/rpa_energy`. The [grid check](../kernel/01_foundations/06_hdf5.py#L445-L466) requires a finite, nonnegative, strictly increasing energy axis in eV. Each channel in Table 7 can have its own number F of energy samples.

| Label | Shape | Interpretation |
| --- | --- | --- |
| `band_gap`, `direct_gap` | `(G,)` each | Fundamental and vertical gaps in the primary reference, eV |
| `ipa_band_gap`, `ipa_direct_gap` | `(G,)` each | Separate independent-particle reference, eV |
| `qp_direct_gap`, `exciton_binding` | `(G,)` each | Direct quasiparticle gap and binding energy, eV |
| `static_polarizability_reduced`, `ionic_polarizability_reduced`, `relaxed_polarizability_reduced` | `(G, 3, 3)` each | Electronic and ionic contributions and their relaxed sum |
| `ipa_spectrum`, `rpa_spectrum`, `bse_spectrum` | `(G, F, 3, 3, 2)` each | Independent-particle, screened and electron–hole response |
| `shg_spectrum` | `(G, F, 3, 3, 3, 2)` | Second-harmonic response on a pump-energy grid |

*Table 7. Canonical optical observations.* IPA denotes the independent-particle approximation, RPA the random phase approximation, BSE the Bethe–Salpeter equation and SHG second-harmonic generation. The last axis stores the real and imaginary parts.

Reduced electronic and ionic tensors have units of Å³ for a molecule, Å² for a wire and Å for a sheet. For bulk material, the dimensionless dielectric increment is 4πα divided by the cell volume. Adding the identity twice when combining contributions would shift the dielectric tensor by one.

The [reference resolver](../kernel/01_foundations/07_quantum_records.py#L920-L945) distinguishes a scalar direct gap from a spinor fundamental gap by the declared energy reference. The [graph conversion](../kernel/01_foundations/04_graphs.py#L202-L214) maps `direct_gap` to `direct_gap_ev` and `qp_direct_gap` to `qp_direct_gap_ev`. The distinction prevents ordering two energies calculated with different Hamiltonians.

Each spectrum carries an [observation convention](../kernel/01_foundations/07_quantum_records.py#L562-L604) that identifies which response the calculation represents. The retarded widths for linear response, electron–hole resonances and the pump occupy `linear_retarded_eta_ev`, `bse_resonant_eta_ev` and `shg_retarded_eta_ev` respectively. Setting `rpa_interband_only` identifies a screened spectrum from which the reference calculation excluded the intraband contribution. The optical metadata distinguish a linear spectrum of unspecified width from one computed with an explicitly zero width.

### Ground and response files for sheets

The [sheet reader](../kernel/17_interfaces/01_sheet_options.py#L225-L265) recognizes an integrated collection tagged `mixed-l1-l2-2d-v1` or a directory containing `ground_2d.h5` with optional `responses.h5`, `mass_l1.h5` and `prototype_holdout.jsonl`. The mass partition supplies pretraining structures and the ground file carries the sheet mechanics. A response fit joins the corresponding optical records to those structures.

The [companion join](../kernel/17_interfaces/02_sheet_data.py#L127-L152) checks the `mixed-2d-response-v1` schema, `ground_row`, sample identifiers and supplied split metadata. The ground identifier is `c2db:` followed by the response identifier. The response file declares electronic, ionic and diagonal excitonic sheet polarizabilities in Å and the second-harmonic sheet response in nm² V⁻¹.

The independent prototype experiment requires a protocol and runs in response mode. Its index excludes the Bethe–Salpeter and second-harmonic tasks, so a prototype score measures transfer only for the retained observables.

## Electronic bands and electron–phonon coupling

The [quantum reader](../kernel/01_foundations/07_quantum_records.py#L59-L155) accepts dense and ragged data. `k_ptr`, `q_ptr` and `block_ptr` delimit the electronic mesh, phonon mesh and orbital blocks of each graph. A block identifier uses local primitive-cell atom indices and an integer lattice translation. A band index belongs to a chosen orbital subspace. Adding the graph's atom offset to that index would change the selected state.

Table 8 distinguishes the stored name from the quantity compared during training. The [band and scattering guide](QUANTUM_BAND_AND_EPC.md) defines the orbital gauge, lattice phase and mass weighting.

| HDF5 dataset | Training name | Physical quantity |
| --- | --- | --- |
| `electronic/H_realspace`, `electronic/S_realspace` | `hamiltonian_realspace_ev`, `overlap_realspace` | Hamiltonian in eV and dimensionless overlap in a common orbital basis |
| `electronic/eigenvalues` | `band_eigenvalues_ev` | Band energies in eV on the supplied wave vectors |
| `electronic/band_gap_ev`, `electronic/direct_gap_ev` | `band_gap_ev`, `band_direct_gap_ev` | Fundamental and direct band gaps |
| `epc/phonon_freq_mev` | `phonon_freq_mev` | Mode energies in meV at each phonon wave vector |
| `epc/g_mnnu` or `epc/g_mnnu_sq` | `epc_g_mev` | A coupling amplitude or its squared magnitude, with the corresponding unit declaration |
| `epc/linewidth_mev` | `electron_linewidth_mev` | Electronic linewidth in meV, optionally resolved by temperature |

*Table 8. Electronic and electron–phonon coupling (EPC) observations.* The coupling comparison uses a magnitude in meV. The complex amplitude also carries the phase. Its squared magnitude is invariant under a phase rotation.

Each coupling dataset declares its `unit` and contains either `g_mnnu` or `g_mnnu_sq`. The [unit conversion](../kernel/01_foundations/07_quantum_records.py#L762-L793) accepts eV or meV for amplitudes and the corresponding squared units for squared magnitudes. Declare `total` for the full interaction or `short` after subtraction of its dipolar part. The [axis convention](INTERFACES.md#electronic-bands-phonons-and-scattering) distinguishes the final band from the initial band. A full width at half maximum (`FWHM`) is twice the half-width used internally.

The optional `epc/dynamical_short` label is a [mass-weighted short-range operator](../kernel/01_foundations/07_quantum_records.py#L488-L520). For n atoms its per-structure shape is `(Q, 3n, 3n, 2)` at Q phonon wave vectors. Declare `unit="eV/angstrom^2/amu"`, `range="short"`, `bloch_gauge="cell"` and the positive `epc_ewald` value or `epc_range_tensor` used for separation. At each wave vector, the mask selects or excludes the entire matrix as a constraint on the fitted energy curvature. During inference the model predicts the modes from its own dynamical matrix.

### Optional wavefunction alignment

The [wavefunction alignment loss](TRAINING_AND_VALIDATION.md#wavefunction-alignment-objective) uses `labels/orbital_hamiltonian` in eV and dimensionless `labels/orbital_eigenvectors`. Each active row supplies both real K × K matrices, with the same rows selected by the two masks. The positive file-wide dimension `wavefunction_dim` can also be [inferred from the matrix shapes](../kernel/01_foundations/05_schema.py#L282-L300).

The [eigensystem check](../kernel/01_foundations/05_schema.py#L209-L280) tests finiteness, Hamiltonian symmetry, column orthonormality and diagonalization of the paired Hamiltonian. Two mathematically valid eigensystems can assign different orbitals to the same row of the Hamiltonian. Preserve the orbital order, subspace, phases, spin channel, wave vector, energy zero and electronic method across the paired observations. Align a nearly degenerate subspace as a whole before selecting individual eigenvectors.

The option `enable_waloss` activates the auxiliary head, and the compatibility field `legacy_wf_head` selects the same readout. Fitting this objective requires paired matrices from an electronic calculation beyond the targets in the [published Neo tiers](https://huggingface.co/datasets/FonaTech/E3-miu-GNN). Electronic calculations with variable band counts or nonorthogonal orbitals use the block schema above.

## Validation commands

The [argon example](TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset) produces `build/cluster-example/clusters.extxyz` and `model.pt`. The following conversion stores energies and forces for all eight training, two validation and two test structures. The exclusive file mode prevents an accidental replacement of an earlier calculation.

```python
import json
from pathlib import Path

import h5py
import numpy as np
from ase.io import read
from E3_miu_GNN import HDF5_SCHEMA_VERSION, HDF5_UNITS

root = Path("build/cluster-example")
frames = read(root / "clusters.extxyz", index=":")
count = len(frames)
groups = [a.info["group_id"] for a in frames]
splits = [a.info["split"] for a in frames]
ptr = np.cumsum([0] + [len(a) for a in frames], dtype=np.int64)

with h5py.File(root / "argon.h5", "x") as f:
    f.attrs["schema_version"] = HDF5_SCHEMA_VERSION
    f.attrs["units_json"] = json.dumps(HDF5_UNITS)
    geom = f.create_group("structures")
    geom["atom_ptr"] = ptr
    geom["atomic_numbers"] = np.concatenate([a.numbers for a in frames])
    geom["positions"] = np.concatenate([a.positions for a in frames])
    geom["cell"] = np.stack([a.cell.array for a in frames])
    geom["pbc"] = np.stack([a.pbc for a in frames])
    labels = f.create_group("labels")
    labels["energy"] = [a.get_potential_energy() for a in frames]
    labels["forces"] = np.concatenate([a.get_forces() for a in frames])
    masks = f.create_group("masks")
    for key in labels:
        masks[key] = np.ones(count, dtype=bool)
    meta = f.create_group("metadata")
    for key, values in {
        "group_id": groups, "parent_id": groups, "split": splits,
        "sample_id": [f"argon-{i}" for i in range(count)],
        "source": ["ASE"] * count, "method_id": ["LennardJones"] * count,
        "energy_reference": ["Ar4-LJ"] * count,
    }.items():
        meta.create_dataset(key, data=values, dtype=h5py.string_dtype())
```

The [summary](../Datasets_Preparation.py#L4590-L4616) and [validator](../Datasets_Preparation.py#L4204-L4547) inspect structure sizes, nonempty atom slices, finite active labels, group assignments and response families. Depending on the labels present, they also examine charge sums, active spin norms, stress symmetry, periodicity and piezoelectric strain axes. For a neutral cell, the sum of the original Born tensors measures the residual in the acoustic sum rule.

```bash
run="$PWD/build/cluster-example"
python3 Datasets_Preparation.py dataset-summary "$run/argon.h5"
python3 Datasets_Preparation.py dataset-validate "$run/argon.h5"
python3 E3_miu_GNN.py evaluate "$run/model.pt" "$run/argon.h5" \
  --device cpu --mode base --split test --output "$run/hdf5-test.json"
```

With the same checkpoint on the reference CPU, the extended XYZ and HDF5 calculations returned identical energy and force errors for the two test structures. Comparing the support counts and residual statistics tests the batched reader as well as the file layout.

```python
import json
from pathlib import Path

root = Path("build/cluster-example")
xyz = json.loads((root / "test.json").read_text())
hdf = json.loads((root / "hdf5-test.json").read_text())
for key in ("energy", "energy_per_atom", "forces"):
    assert xyz["metrics"][key] == hdf["metrics"][key]
```

### Importing structures and packing composite arrays

The [`dataset-extxyz` converter](../Datasets_Preparation.py#L692-L719) keeps the eight training structures, two validation structures and two test structures in their original partitions. Frames from the same physical group stay together. The converter uses the stable hash for groups with no assigned partition. Each metadata column contains one entry per structure.

```bash
python3 Datasets_Preparation.py dataset-extxyz "$run/clusters.extxyz" "$run/converted.h5"
python3 Datasets_Preparation.py dataset-validate "$run/converted.h5"
```

The [Python interface](../Datasets_Preparation.py#L667-L689) accepts either a sequence of structures or an iterator over a trajectory. A prescribed spin direction or electric field can enter the Hamiltonian with zero regression weight. The mask then excludes that quantity from the loss.

The `--resplit` option assigns every group by the stable hash and enforces element coverage in training. For the argon example, this partition places ten structures in training, one in validation and one in testing.

```bash
python3 Datasets_Preparation.py dataset-extxyz "$run/clusters.extxyz" "$run/grouped.h5" --resplit
python3 Datasets_Preparation.py dataset-summary "$run/grouped.h5"
```

A composite containing embedded Parquet shards can store the same selected rows as packed HDF5 arrays. For this conversion `COMPOSITE` points to the input file. The destination contains the response records, packed atomic arrays and the correspondence between selected and original rows.

```bash
python3 Datasets_Preparation.py dataset-composite-pack-omat "$COMPOSITE" \
  --output build/packed.h5 --report build/packing.json
python3 Datasets_Preparation.py dataset-composite-validate build/packed.h5
```

For an authorized, complete Neo directory, set `NEO_ROOT` to the directory containing `canonical/`. The [hierarchy audit](../Datasets_Preparation.py#L3757-L3878) tests nesting in the order given, while the composite validator checks the sources of a packed archive.

```bash
neo="${NEO_ROOT:?Set NEO_ROOT to the Neo data directory}/canonical"
python3 Datasets_Preparation.py dataset-tier-audit \
  --tier "tiny=$neo/neo_tiny_l1_l2_l3.h5" \
  --tier "small=$neo/neo_small_l1_l2_l3.h5" \
  --tier "standard=$neo/neo_mixed_l1_l2_l3.h5"
python3 Datasets_Preparation.py dataset-composite-validate "$neo/neo_se_l1_l2_l3.h5"
```

The [viewer builder](../Datasets_Preparation.py#L5300-L5562) exports label coverage, tier counts and a bounded set of structure examples. The training reader continues to use the complete physical arrays. For a collection rooted at `NEO_ROOT`, the following command places the tables in a separate output directory.

```bash
python3 Datasets_Preparation.py dataset-viewer-build "$NEO_ROOT" \
  --output-directory build/neo-viewer
```

The [topology cache](../kernel/02_archives/02_topology.py#L3-L59) stores edge indices, edge counts and dictionaries of periodic shifts in the directory selected by `E3MU_GRAPH_CACHE_DIR`. Successive epochs can reuse that topology when the source, selection, cut-off and neighbor implementation remain unchanged. The data loader continues to read coordinates and labels from their source arrays.

## Redistribution boundary

The [project license](../LICENSE) covers original project code and documentation. The [release notice](../NOTICE.md#dataset-boundary) and the [source attribution ledger](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/main/LICENSES_AND_ATTRIBUTION.md) record the independent source terms. These include MIT for MPtrj, CC BY 4.0 for JARVIS, QM7-X, SO3LR, SCFNN and the identified OMat24 distributions, and GPL-3.0 for DeepSPIN.

The [Tiny inventory](../datasets/README.md) gives the population of each source in each partition. Selection by source preserves the existing group assignments, while changing the counts of observed components that enter a loss.
