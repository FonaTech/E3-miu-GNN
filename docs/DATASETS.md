# Atomic datasets, physical units and label coverage

Two electronic calculations on the same periodic box of water can give different dipoles even when all atomic coordinates coincide. The difference may record the response of the electrons to an electric field. Measuring that response requires both field values and a consistent choice of the periodic dipole branch.

Neo groups calculations of the same physical system while retaining the electronic method, charge state and available observations for each structure. A total energy constrains the potential surface at one geometry, while a force constrains its local slope. A Born effective charge measures how that force responds to the electric field. The combination of labels on each structure determines which of these derivatives a fit can constrain directly.

## Storage and units

An applied field specifies the physical state even when the only quantity fitted is the dipole. The [dataset adapters](../kernel/17_interfaces/07_adapters.py) carry the field into the calculation and attach a separate weight to each training target. The [manifest](../kernel/17_interfaces/06_manifest.py) records the periodic dimensions, reference conventions and number of observations available to each objective before the first graph is built.

**Table 1. Storage formats and the association of related observations.** HDF5 denotes Hierarchical Data Format version 5. A packed archive links separate arrays by offsets. In a trajectory produced with the Atomic Simulation Environment (ASE), each frame stores its own atomic structure and calculated properties.

| Reader | Format | Fields and conventions |
| --- | --- | --- |
| [Canonical HDF5](../kernel/01_foundations/06_hdf5.py) | `e3mu-hdf5-v1` | `structures/atom_ptr` delimits atom rows. The `labels/`, `masks/` and `metadata/` groups hold measurements, availability and provenance. |
| [Composite HDF5](../kernel/02_archives/README.md) | `e3mu-composite-hdf5-v1` | The archive combines a response collection with packed OMat24 structures, selection indices and atomic references. |
| [Sheet archives](../kernel/17_interfaces/02_sheet_data.py) | `Mixed2DArchive` | Ground-state data and optional response data share sample identifiers. The companion reader checks the `mixed-2d-response-v1` schema. |
| [Extended XYZ](../kernel/01_foundations/04_graphs.py) | `.xyz`, `.extxyz` and gzip variants | `DatasetKeys` maps energy, forces, fields and other targets to the names used in the file. |
| [ASE trajectories](../kernel/17_interfaces/07_adapters.py#L96) | `.traj` | The reader uses stored single-point results, atom arrays and frame metadata. A parent identifier can group related frames. |
| [Parquet](../kernel/17_interfaces/07_adapters.py#L128) | `.parquet` | The adapter recognizes OMat24 columns. Other trajectories require the metadata field `kai2_units=ase-eV-A-tensile` and a group, parent or material identifier. |

The [unit registry](../kernel/01_foundations/05_schema.py#L158-L206) uses electronvolts (eV) for energy, ångströms (Å) for distance and eV/Å for forces. A positive normal stress denotes tension in the ASE convention. Converting a compression-positive stress from kilobars to eV/Å³ therefore requires a negative factor, $`-0.0006241509074460763`$. A virial also requires division by the physical volume, while an intensive stress already includes this normalization.

The length unit enters a dipole linearly and a dispersion coefficient to the sixth power. The [QM7-X reader](../Datasets_Preparation.py#L731-L849) converts the published atomic dipoles from elementary charge times bohr to elementary charge times ångström using $`a_0=0.529177210903`$ Å. For an atomic dispersion coefficient in hartree times bohr⁶, the corresponding factor is $`E_{\mathrm h}a_0^6`$, with $`E_{\mathrm h}`$ in electronvolts. The archive records the result in eV Å⁶.

## Source families and physical observations

Electronic calculations on the same atoms can differ in their potential energy zeros, coordinate frames and spin conventions. Neo retains a common energy reference for Materials Project trajectories while using several independent collections for the response of molecules and solids. The [source selection and conversion rules](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/SOURCES_AND_PROCESSING.md) specify which measurements enter the mixture and which remain in the individual source files.

**Table 2. Sources and physical observations retained in Neo.** A group contains the configurations that remain together during partitioning. The electronic reference determines which of the available measurements can share a loss with other families. Some source files contain additional energy and force arrays.

| Source | Observations retained in the mixture | Physical grouping |
| --- | --- | --- |
| Materials Project trajectories (MPtrj) | Energies with MP2020 corrections, forces, stress and available magnetic moments | Frames of one material |
| JARVIS density functional perturbation theory (DFPT) | Stress, Born effective charges and clamped-ion piezoelectric tensors at one geometry | Calculations on the same crystal |
| QM7-X | Molecular and atomic polarizabilities, charges, dipoles and atomic dispersion coefficients | Conformers of a molecule |
| SO3LR | Charges, atomic dipoles and molecular dipoles for DES15K, TorsionNet500 and SPICE dipeptides | Configurations of the original molecular parent |
| Self-consistent field neural network (SCFNN) water data | Field, cell dipole and neutral total charge | Different fields at one periodic geometry |
| DeepSPIN nickel oxide | Spin directions, magnetic moments and effective fields on nickel | Original magnetic blocks |
| Water, water dimers and methylammonium lead iodide | Born effective charges at zero field and fixed neutral charge | Structures from the three restricted source archives |
| Open Materials 2024 (OMat24) | Periodic energies, forces and stresses from the ColabFit collections | Material families across the packed foundation |

### Atomic and magnetic forces in nickel oxide

A measured small moment identifies a different magnetic state from a configuration with no moment measurement. In MPtrj a magnitude of at least 0.05 Bohr magnetons defines a unit spin along the third axis with the sign of the recorded moment. Smaller moments identify nonmagnetic sites within a labeled configuration. A missing array leaves the structure outside the moment loss.

The [DeepSPIN nickel oxide archive](https://github.com/yangtengleo/DeepSPIN#data-preparation) contains 32 physical atoms and 16 auxiliary sites. An auxiliary site at displacement $`\mathbf d_i`$ relative to its nickel atom specifies the unit spin direction $`\mathbf S_i`$. After periodic wrapping, the nominal distance $`\ell=0.4`$ Å and moment magnitude $`m_0=1.2737\,\mu_{\mathrm B}`$ give

```math
\mathbf S_i=\frac{\mathbf d_i}{\lVert\mathbf d_i\rVert},\qquad \lVert\mathbf d_i\rVert\simeq\ell,\qquad
\mathbf m_i=m_0\mathbf S_i .
```

The last 16 vectors in `force.raw` are [magnetic forces](https://github.com/deepmodeling/deepmd-kit/blob/f8a0b3128e51ee523515cce26e520dde09a973f9/deepmd/model/ener.py#L389-L425) on the nickel moments. The [magnetic loss](https://github.com/deepmodeling/deepmd-kit/blob/f8a0b3128e51ee523515cce26e520dde09a973f9/deepmd/loss/ener.py#L477-L496) compares these vectors with their predictions independently of the Cartesian force residuals on the 32 physical atoms. Changing the independent variable from the magnetic moment to the unit spin gives the effective field in energy units,

```math
\mathbf H_i^{\mathrm{mag}}=-\frac{\partial U}{\partial\mathbf m_i},
\qquad
\mathbf H_i^{\mathrm{eff}}
=-\frac{\partial U}{\partial\mathbf S_i}
=m_0\mathbf H_i^{\mathrm{mag}} .
```

Only the coordinate transformation depends on the distance between the nickel atom and its auxiliary site. For a magnetic force expressed in eV per Bohr magneton, the numerical factor for the unit-spin derivative is 1.2737. The magnetic loss therefore counts 16 nickel sites in each configuration, independently of the number of oxygen atoms.

### Stress and electric response in the same crystal

The [DFPT conversion](../Datasets_Preparation.py#L1622-L1751) keeps each ion's Born tensor so that a uniform translation of the crystal provides a direct test of charge conservation. For a neutral insulator, the sum over ions must vanish. Subtracting the mean tensor over ions before forming the sum would remove the residual that measures the accuracy of translational invariance.

The [JARVIS selection](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/SOURCES_AND_PROCESSING.md) retains tensors with a maximum absolute component of at most 50 elementary charges. For an entire unit cell, the maximum absolute component of the sum over ions must remain within 0.5 elementary charges. The second test can detect a small systematic error per ion that accumulates across an entire unit cell. Of the 120 selected calculations, 112 met both conditions and supply stress, Born charge and piezoelectric observations together.

A piezoelectric measurement couples the electric polarization index to two symmetric strain indices. The converter expands the six source columns `XX YY ZZ XY YZ ZX` into Cartesian pairs, assigning the same shear value to the two permutations. A symmetric strain contains both $`\eta_{xy}`$ and $`\eta_{yx}`$, so the Cartesian contraction already includes the two shear contributions.

## Canonical ragged HDF5

The root attribute `schema_version="e3mu-hdf5-v1"` selects the canonical schema for training and evaluation. The [canonical layout](../kernel/01_foundations/06_hdf5.py) stores $`G`$ structures containing a total of $`N`$ atoms in two sets of arrays. Structure arrays have $`G`$ rows, while the individual atoms occupy contiguous intervals of a packed array with $`N`$ rows. The offset shared by coordinates and atomic targets identifies which quantities refer to the same site.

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

For structure $`i`$, the half-open interval from `atom_ptr[i]` to `atom_ptr[i+1]` selects its positions, forces, spins and atomic charge tensors. For a Neo configuration with measured forces, one structure-level flag selects all the Cartesian components in that interval. An active component whose value is zero constrains the prediction to vanish. An inactive component contributes neither a residual nor a count to the loss.

For an unweighted squared error, let $`\Omega_t`$ contain the observed pairs of structure and component indices for target $`t`$. For a force target, the component index enumerates a Cartesian direction and an atom within the structure. On a nonempty observation set the component mean is

```math
\mathcal L_t =
\frac{1}{\lvert\Omega_t\rvert}
\sum_{(i,c)\in\Omega_t}
\left(\widehat y_{itc}-y_{itc}\right)^2 .
\tag{1}
```

Fully labeled structures with four and six atoms contribute 30 force components to the denominator in Eq. (1). If only the larger structure has force measurements, the sum and the denominator both use its 18 components. Selecting entries before reduction also keeps nonfinite placeholders outside the arithmetic. The [training objective](TRAINING_AND_VALIDATION.md#mask-aware-objective) supports component masks, variable weights and nonlinear penalties.

For a charged system the known total charge constrains the Hamiltonian independently of any measured partial charges. The [graph loader](../kernel/01_foundations/07_quantum_records.py#L1006-L1063) can also carry a prescribed field, spin or reference spin with zero regression weight. Record a known neutral charge explicitly when the physical preparation fixes the total number of electrons in a cell.

## Partitioning related structures

A trajectory frame and its neighbor often differ less than two configurations sampled independently from equilibrium. Randomly splitting individual frames can place nearly identical environments in training and evaluation. Use the same partition for all variants of one physical parent, including trajectory frames, molecular conformers, field perturbations, spin variants and strained copies of a reference cell.

A separate `response_family_id` identifies the series of perturbations used to estimate a derivative. Before fitting an energy offset or selecting a subset, assign a common parent to equivalent cells and structures shared across sources. The [stream planner](../kernel/01_foundations/06_hdf5.py#L471-L574) compares the assigned splits for those parent identifiers.

For groups without a prescribed partition, the [stable assignment](../kernel/01_foundations/05_schema.py#L371-L378) uses the first eight hexadecimal digits of the SHA-256 digest of the UTF-8 group identifier. The resulting integer modulo 100 selects training for values 0–79, validation for 80–89 and testing for 90–99. A long trajectory increases the fraction of individual structures in its assigned partition while adding a single parent.

An independent validation score requires at least two eligible parents after test groups have been reserved. If only one parent remains, the training and validation loaders share its records. Check that `group_overlap` is empty before using the validation loss for model selection.

The [preparation routine](../Datasets_Preparation.py#L192-L250) can move an entire group into training to cover a species absent there. Once every element is represented, a held-out composition probes transfer to another combination of known elements. Transfer to a new element requires a split by species and a model that can represent that element.

## Neo collections

The [July 2026 Neo summary](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/viewer/tier_summary.parquet) describes four canonical collections and three composites. Tiny and Small sample the same physical sources as Standard, while Large includes longer trajectories of individual materials. A composite file contains a complete response collection and a packed selection of OMat24 configurations with separate energy references.

**Table 3. Structure counts, atom counts and archive sizes in the Neo tier summary.** The Neo column counts the embedded response component once. Composite sizes also include the packed foundation arrays. Sizes use the byte counts in the summary, with $`2^{20}`$ bytes per mebibyte (MiB) and $`2^{30}`$ per gibibyte (GiB).

| Collection | Layout | Neo structures | OMat24 structures | Total structures | Atoms | Archive size |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | Canonical | 5,780 | 0 | 5,780 | 394,755 | 20.01 MiB |
| Small | Canonical | 16,703 | 0 | 16,703 | 1,069,318 | 51.22 MiB |
| Standard | Canonical | 46,414 | 0 | 46,414 | 2,316,736 | 123.67 MiB |
| SE | Composite | 46,414 | 559,279 | 605,693 | 12,767,209 | 706.86 MiB |
| Large | Canonical | 613,267 | 0 | 613,267 | 17,760,024 | 1.22 GiB |
| Plus | Composite | 613,267 | 25,206,004 | 25,819,271 | 488,227,614 | 38.24 GiB |
| Max | Composite | 613,267 | 100,670,282 | 101,283,549 | 1,899,323,661 | 128.56 GiB |

Within `canonical/`, the archives use the naming pattern `neo_<tier>_l1_l2_l3.h5` with lowercase tier names. Standard uses `neo_mixed_l1_l2_l3.h5`. A [coverage calculation](REPRODUCIBILITY.md#structure-counts-and-label-coverage) on the much smaller Tiny file already distinguishes the stress sample from the energy and force sample.

### Sampling and split counts

The [tier builder](../Datasets_Preparation.py#L3128-L3458) assigns each source a sampling weight proportional to the square root of its population in the parent collection. For a pair of sources whose populations differ by a factor of four, their sampling weights differ by a factor of two. The [published selection](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/reports/neo_tiny_stress_build.json) used seed 20260720 and stratified on source, split, label family, element, chemical complexity and atom count.

Sources with at most 128 structures enter the portable collections in full. For other sources the limit per group is two structures in Tiny and four in Small. The [hierarchy check](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/reports/neo_tier_stress_hierarchy_audit.json) confirms that Tiny is contained in Small and Small in Standard. A held-out evaluation of a Standard fit on Tiny uses the corresponding evaluation partition to exclude the overlapping training rows.

**Table 4. Physical groups and split populations by collection.** The [canonical partitions](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/RELEASE_MANIFEST.json) count structures in each split. Composite archives retain distinct physical groups in their foundation and response components. Their [validation records](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/reports/neo_se_stress_validation.json) give the combined populations.

| Collection | Groups | Elements | Periodic structures | Training | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tiny | 5,017 | 85 | 3,769 | 4,539 | 627 | 614 |
| Small | 13,246 | 85 | 11,859 | 13,319 | 1,698 | 1,686 |
| Standard | 28,445 | 85 | 28,284 | 37,192 | 4,541 | 4,681 |
| Large | 152,519 | 87 | 511,274 | 492,759 | 59,813 | 60,695 |
| SE | By component | 89 | 587,563 | 485,154 | 59,229 | 61,310 |
| Plus | By component | 89 | 25,717,278 | 20,677,716 | 2,530,266 | 2,611,289 |
| Max | By component | 89 | 101,181,556 | 81,124,891 | 9,904,050 | 10,254,608 |

Grouping can have a pronounced effect on the number of independent observations. The [nickel oxide sample](../datasets/README.md#observations-within-a-group) contains five blocks of twenty configurations, with four blocks for training and one for validation. Its effective-field observations span 80 training and 20 validation structures. In periodic water, measurements at different fields on the same nuclear configuration stay in the same partition.

### Composite packed tiers

A composite file uses the `e3mu-composite-hdf5-v1` schema. The two components have independent indexing schemes for the structures and their constituent atoms. The canonical root stores the response structures, and the [selector](../kernel/02_archives/04_streams.py#L595-L607) maps foundation rows to the corresponding packed atomic intervals. Counting intervals in the root `structures/atom_ptr` alone would omit 559,279 structures in SE.

```text
structures/   labels/   masks/   metadata/     embedded response records
selection/
    source_order                             original shard
    row_index                                materialized row
    source_row_index                         original Parquet row
    split_code                               0 train, 1 validation, 2 test
    atom_count                               structure size for batching
sources/omat24/packed/
    atom_ptr  atomic_numbers  positions  cell  pbc
    energy  forces  stress  stress_volume_normalized
    configuration_id  material_id  source_row_index
atomic_reference/                            foundation statistics
```

The [foundation build](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/reports/neo_max_build.json) spans 635 Parquet shards. Removing 154,252 repeated configuration identifiers leaves 100,670,282 distinct structures in the Max selection. Plus selects material families by hashing their identifiers with a probability of one quarter, while SE targets a stratified fraction of 1/180. The [packed representation](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/DATA_SCHEMA.md) retains double-precision values and the index of the original row in its source shard.

During [base fitting](../kernel/02_archives/05_ingestion.py#L291-L315), the sampler draws from the OMat24 foundation. Response fitting draws from the embedded Neo component and joint fitting admits both. The [training reader](../kernel/02_archives/04_streams.py#L659-L672) masks the embedded total energies during response and joint fitting while retaining their force and response observations. As a result, an archive can contain more total energies than the number used by a particular training stage.

### Observations by target

The [target inventory](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/viewer/label_coverage/train) counts structures that carry a given measurement. A molecule with charges on all its atoms contributes one structure to the charge count, independently of its size. To count simultaneous measurements, intersect the relevant masks on the same rows.

**Table 5. Structures carrying each physical observation in the canonical collections.** Each count refers to one target or to the common population of the named targets. The Born charge rows partition the total by source. The atomic coefficient C₆ controls the leading dipole dispersion term.

| Observation | Tiny | Small | Standard | Large |
| --- | ---: | ---: | ---: | ---: |
| Energy and forces | 1,912 | 8,131 | 22,761 | 505,736 |
| Cauchy stress | 2,024 | 8,243 | 22,873 | 505,848 |
| Field and total charge (inputs) | 3,768 | 8,472 | 23,553 | 107,431 |
| Dipole | 3,145 | 7,810 | 22,891 | 106,769 |
| Atomic charges and atomic dipoles | 2,011 | 4,844 | 18,130 | 101,993 |
| Molecular and atomic polarizabilities and atomic C₆ | 302 | 406 | 4,060 | 43,430 |
| Born effective charge, all sources | 623 | 662 | 662 | 662 |
| Born effective charge, JARVIS | 112 | 112 | 112 | 112 |
| Born effective charge, restricted sources | 511 | 550 | 550 | 550 |
| Clamped-ion piezoelectric tensor | 112 | 112 | 112 | 112 |
| Spins and magnetic moments | 1,074 | 4,320 | 12,100 | 73,029 |
| Effective magnetic field | 100 | 100 | 100 | 100 |
| Stress and spins on the same structure | 974 | 4,220 | 12,000 | 72,929 |
| Paired magnetoelastic stress | 0 | 0 | 0 | 0 |
| Separate dispersion energy or forces | 0 | 0 | 0 | 0 |
| Fitted exchange, anisotropy or antisymmetric exchange | 0 | 0 | 0 | 0 |
| Paired orbital matrices for wavefunction alignment | 0 | 0 | 0 | 0 |

In Tiny, all 1,912 structures with energies also contain forces and stress. Another 112 crystals have stress, Born effective charges and piezoelectric tensors, bringing the stress count to 2,024. Embedding this response set preserves its stress observations. In a composite collection, each [OMat24 structure](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/viewer/source_coverage.parquet) contributes an additional stress measurement on the simulation cell used for that configuration. The resulting totals are 582,152 in SE, 25,711,852 in Plus and 101,176,130 in Max.

The three restricted sources contribute 100 water cells, 150 water dimers and 261 methylammonium lead iodide cells to Tiny. Small and the larger collections include 300 of the lead iodide cells. The number of Born tensors thus changes only through the sampling of the lead iodide archive. Counting the JARVIS observations gives 623 labeled structures in Tiny and 662 in each of the other collections. The 112 JARVIS structures remain common to all seven collections.

Figure 1 compares structure counts with the fraction of structures carrying each label. In a uniform sample of 1,000 structures the expected number with a Born tensor falls from 14.3 in Standard to 1.08 in Large. The probability of drawing a labeled structure depends on the selected training population and the [allocation of structures to batches](MULTISOURCE_AND_CALIBRATION.md#allocation-within-a-batch).

![The population increases across the four canonical collections. The Born charge count stops growing in Small. The fraction with a measured Born tensor continues to fall.](assets/generated/dataset-tiers.png)

**Figure 1. The growth of Neo and the availability of physical measurements.** Each point in (a) counts structures in one canonical collection. Each fraction in (b) uses the population of that collection as its denominator, including structures from the three restricted sources. The logarithmic scales resolve the different rates at which energy and response coverage change.

### Direct supervision of the physical modules

The [eleven modules](ARCHITECTURE.md#execution-by-physical-dependency) have overlapping sets of observations. A JARVIS crystal counts once toward charge equilibration through its Born and piezoelectric tensors. It also contributes to the energy calculation through its stress. A crystal with a stress measurement supplies a first strain derivative, while direct supervision of the elastic modulus requires a second derivative.

**Table 6. Structures with at least one direct target for each physical module.** The four tier columns count structures from public sources under their respective source terms. The restricted column gives additional structures in Tiny and in each larger tier, respectively. The final column identifies the observation that supervises each module. A structure contributes at most once to each row.

| Physical module | Tiny | Small | Standard | Large | Restricted | Target |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Potential energy | 2,024 | 8,243 | 22,873 | 505,848 | 0 | Energy, forces or stress |
| Charge equilibration | 3,257 | 7,922 | 23,003 | 106,881 | 511 / 550 | Charges, dipoles, Born charges or piezoelectricity |
| D4 dispersion | 302 | 406 | 4,060 | 43,430 | 0 | Atomic C₆ coefficients |
| Spin Hamiltonian | 1,074 | 4,320 | 12,100 | 73,029 | 0 | Moments or effective fields |
| Elasticity | 0 | 0 | 0 | 0 | 0 | Stiffness under strain |
| Static response | 302 | 406 | 4,060 | 43,430 | 0 | Molecular or atomic polarizability |
| Linear optics | 0 | 0 | 0 | 0 | 0 | Band gaps or frequency-dependent linear response |
| Excitons | 0 | 0 | 0 | 0 | 0 | Binding energies or electron–hole spectra |
| Second harmonic | 0 | 0 | 0 | 0 | 0 | Second-order response at a specified pump energy |
| Electronic bands | 0 | 0 | 0 | 0 | 0 | Orbital blocks, eigenvalues or band edges |
| Electron–phonon coupling | 0 | 0 | 0 | 0 | 0 | Phonons, scattering amplitudes or linewidths |

The QM7-X sample is nested across Tiny and Standard. Matching by sample identifier recovers all 246 training, 24 validation, and 32 test geometries of Tiny in the corresponding Standard partitions. The [molecular comparison](BENCHMARKS.md#molecular-identity-and-connectivity) uses these shared records to hold the test geometries fixed as the training set grows.

Chemical coverage can vary even when the partition preserves molecular identity. In Standard, eleven chlorinated molecules occur in training and three in testing, with twenty geometries per molecule. The validation partition contains no chlorine. The [error by molecular identity](BENCHMARKS.md#error-by-molecular-identity) resolves how individual test molecules contribute to the pooled electric response errors.

The public charge-equilibration count in Standard combines 22,891 structures with dipoles and 112 JARVIS crystals. The atomic charge and dipole labels occur within the molecular dipole population. Among those molecules, the 4,060 QM7-X structures with atomic dispersion coefficients also carry molecular and atomic polarizabilities. Both the dispersion coefficient objective and the static response objective receive a contribution from each of those molecules.

A spin-dependent stress difference requires a reference spin state at the same geometry, strain and electronic method. The stress and spin arrays in these collections specify a single magnetic state on each labeled structure. Likewise, the effective field constrains the derivative of the combined spin energy. Independent rotations of the spins help distinguish exchange, single-ion anisotropy and antisymmetric exchange in that derivative.

The [module counts](assets/generated/neo-coverage.json) use the [source registry](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/provenance/source_registry.json), the target masks and the intersections in the build reports. Six modules have no direct observations in the seven-tier inventory. The sheet and orbital formats below carry the additional stiffness, optical, electronic and vibrational targets for those modules.

The [counting script](assets/scripts/measure_neo_coverage.py) uses PyArrow to combine the public aggregate tables with the source counts of each canonical and composite collection. Run the first command to obtain the complete inventory and the second to reproduce Figure 1. Both use the same cached tables in `build/neo-metadata`.

```bash
python3 docs/assets/scripts/measure_neo_coverage.py --fetch \
  --output build/neo-coverage.json
python3 docs/assets/scripts/plot_neo_coverage.py \
  --manifest build/neo-metadata/RELEASE_MANIFEST.json \
  --coverage build/neo-metadata/viewer/label_coverage.parquet \
  --output build/dataset-tiers.png
```

With a local Tiny archive, add `--tiny "$NEO_ROOT/canonical/neo_tiny_l1_l2_l3.h5"` to the first command. This option counts the unions of the masks on individual structures and checks the partition assigned to each physical group. The same checks recover the joint stress, Born charge and piezoelectric population directly.

### Dipole changes in periodic water

[Gao and Remsing](https://zenodo.org/records/5521328) calculated the dipoles of periodic cells containing 64 water molecules at zero and finite electric fields. In the [self-consistent field model](https://doi.org/10.1038/s41467-022-29243-2), the electric field displaces the electronic charge centers while the positions of the nuclei remain fixed. Matching two calculations by nuclear geometry isolates this electronic response.

The [Tiny inventory](../datasets/README.md#source-populations) contains 460 zero-field and 674 finite-field records. A total of 127 groups contain a pair with the same cell, ordered species, positions and partition. Each pair compares the electric dipoles at zero field and at one of two nonzero field strengths along the third Cartesian axis.

A periodic cell dipole is defined up to the transport of an integer charge across a lattice vector. Let $`A`$ have the lattice vectors as rows and write the cell dipole as the row vector $`\mathbf m`$. With $`e`$ the elementary charge, the reduced coordinate and principal displacement are

```math
\begin{aligned}
\mathbf u&=(\mathbf m/e)A^{-1},\\
w(x)&=x-\lfloor x+\tfrac12\rfloor,\\
\Delta\mathbf m&=e\,w(\mathbf u_{\mathcal E}-\mathbf u_0)\,A .
\end{aligned}
\tag{2}
```

The map $`w`$ acts separately on each reduced component and places the change in the half-open interval $`[-1/2,1/2)`$. Adding a lattice quantum to either endpoint preserves the inferred difference. The [endpoint construction](PAPER.md#paired-dipoles-in-periodic-water) follows a continuous branch when the transported charge along each reduced coordinate stays within half a period. Larger excursions require intermediate fields to track the branch.

Figure 2 shows one axial coordinate crossing the end of a period from $`+0.464`$ to $`-0.491`$. Direct subtraction gives about $`-0.955`$ of a period, while the continuous displacement over the short arc is $`+0.045`$. Three pairs in each field population require this adjustment of the axial coordinate.

![The dipole coordinate crosses its periodic boundary for six pairs. A circular plot identifies the small displacement along a continuous branch. The secant distributions overlap at both field strengths.](assets/generated/paired-water-response.png)

**Figure 2. Electronic dipole response of periodic water at fixed nuclei.** The reduced endpoint coordinates (a) and the period of one component (b) identify a crossing of the polarization branch. Panel (c) shows the changes for all matched pairs. Bars in (d) span the central half of the ratios of dipole change to applied field. The [analysis](assets/scripts/measure_water_response.py) matches the water configurations by geometry and converts the reduced differences to Cartesian dipoles. Calculations by [Gao and Remsing](https://zenodo.org/records/5521328) under the [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/).

The separation between candidate images becomes especially small for training pair `SCFNN:finite-field:102781`. Its zero-field and finite-field records have the same cell and nuclear coordinates. For a field of 0.1 V/Å the reduced increment is $`(-0.31098,-0.12203,-0.49057)`$. Wrapping the stored endpoints changes the first component by one period. The third component lies 0.00943 of a period inside the nearest-image boundary.

Of the [neighboring images](assets/experiments/water-response-fit.json), the two closest increments have norms 7.804 and 8.010 e Å. They differ by one quantum along the third lattice vector. The endpoints identify the shorter increment, while the winding of a continuous field path would require intermediate observations. The [water fits](BENCHMARKS.md#finite-field-response-of-periodic-water) retain this pair and quantify its influence on the bond model.

The [paired observations](assets/generated/paired-water-response.json) give a median dipole change of 0.6935 e Å at 0.1 V Å⁻¹ for 54 pairs. At the higher field of 0.2 V Å⁻¹ the median reaches 1.3847 e Å for 73 pairs. A secant through the two observations on each geometry provides a common scale for comparing the field populations. The median secants are 6.935 and 6.923 e Å² V⁻¹, respectively. The two populations sample different configurations, so a nonlinear derivative at one geometry would require another field value for that same configuration.

The [paired calculation](REPRODUCIBILITY.md#finite-field-response-of-periodic-water) also changes the branch chosen for an endpoint. Equation (2) gives the same Cartesian displacement after this change. A comparison of predicted and measured field responses must use a consistent branch convention on both sides.

## Mechanical and electromagnetic targets

A measured stress and a stiffness matrix can have the same array shape while operating on different spaces. The [canonical shapes](../kernel/01_foundations/05_schema.py#L3-L69) distinguish site quantities, tensors in the laboratory frame and matrices acting on symmetric strain components. The distinction matters most when a sheet is tilted in the simulation cell.

**Table 7. Mechanical, electric and magnetic fields in the canonical archive.** $`G`$ counts structures, $`N`$ counts atoms and $`e`$ denotes the elementary charge. The effective exchange and anisotropy labels describe a magnetic mapping fitted to the structure as a whole. The corresponding bond or site coefficients have their own indices inside the Hamiltonian.

| Label | Shape | Unit |
| --- | --- | --- |
| `energy`, `energy_base`, `energy_dispersion` | `(G,)` each | eV per structure |
| `forces`, `forces_base`, `forces_dispersion` | `(N, 3)` each | eV/Å |
| `stress`, `magnetoelastic_stress` | `(G, 3, 3)` each | eV/Å³ |
| `stress_sheet`, `stiffness_sheet` | `(G, 3, 3)` each | N/m |
| `stress_wire` | `(G, 3, 3)` | eV/Å |
| `binding_energy_areal` | `(G,)` | meV/Å² |
| `field`, `total_charge` | `(G, 3)`, `(G,)` | V Å⁻¹, e |
| `charges`, `atomic_dipoles`, `dipole` | `(N,)`, `(N, 3)`, `(G, 3)` | e, e Å, e Å |
| `polarizability`, `atomic_polarizability` | `(G, 3, 3)`, `(N, 3, 3)` | Å³ |
| `c6`, `bec` | `(N,)`, `(N, 3, 3)` | eV Å⁶, e |
| `piezoelectric` | `(G, 3, 3, 3)` | C m⁻² |
| `spins`, `reference_spins`, `magnetic_moments` | `(N, 3)` each | Dimensionless for spins, Bohr magnetons for moments |
| `effective_field`, `Di` | `(N, 3)`, `(N, 3, 3)` | eV per unit spin, eV |
| `J_effective`, `DMI_effective`, `Di_effective` | `(G,)`, `(G, 3)`, `(G, 3, 3)` | eV |

For a sheet, the mechanical loss uses the block of the Cartesian stress tensor projected onto the two periodic directions. In a frame attached to the sheet, the stiffness instead maps the Mandel strain components $`(\eta_{xx},\eta_{yy},\sqrt{2}\eta_{xy})`$ to their conjugate stresses. The factor $`\sqrt{2}`$ ensures that the ordinary dot product of these three-vectors reproduces the Cartesian double contraction.

A tilted sheet needs [orthonormal measurement axes](../kernel/01_foundations/04_graphs.py#L108-L190) in `metadata/stiffness_sheet_frame`, or the value `lattice` for the lattice convention. Rotate these axes together with the geometry when changing the Cartesian frame. Only the two periodic vectors enter the reference area, so changing the height of a vacuum layer leaves that area fixed.

## Spectra and electronic response

A frequency-dependent response needs an energy grid, a tensor convention and a mask specifying the observed spectral components. For a screened linear spectrum, supply `labels/rpa_spectrum`, `masks/rpa_spectrum` and `grids/rpa_energy`. The [grid check](../kernel/01_foundations/06_hdf5.py#L447-L468) requires finite, nonnegative energies in strictly increasing order. Each response can have a different number of samples.

**Table 8. Electronic gaps, polarizabilities and frequency-dependent response.** $`F`$ counts energy samples on the grid of each observation. The final axis of a complex spectrum stores the real and imaginary components. IPA denotes the independent-particle approximation, RPA the random phase approximation, BSE the Bethe–Salpeter equation and SHG second-harmonic generation.

| Label | Shape | Interpretation |
| --- | --- | --- |
| `band_gap`, `direct_gap` | `(G,)` each | Fundamental and vertical gaps in the primary reference, eV |
| `ipa_band_gap`, `ipa_direct_gap` | `(G,)` each | Separate independent-particle reference, eV |
| `qp_direct_gap`, `exciton_binding` | `(G,)` each | Direct quasiparticle gap and binding energy, eV |
| `static_polarizability_reduced`, `ionic_polarizability_reduced`, `relaxed_polarizability_reduced` | `(G, 3, 3)` each | Electronic and ionic contributions and their relaxed sum |
| `ipa_spectrum`, `rpa_spectrum`, `bse_spectrum` | `(G, F, 3, 3, 2)` each | Independent-particle, screened and electron–hole response |
| `shg_spectrum` | `(G, F, 3, 3, 3, 2)` | Second-harmonic response on a pump-energy grid |

The reduced electronic and ionic tensors have units of Å³ for a molecule, Å² for a wire and Å for a sheet. For a bulk material with polarizability volume $`\alpha`$, the tensor $`4\pi\alpha/V`$ is a dimensionless dielectric increment. Add the electronic and ionic increments before adding the identity once to recover the relative static dielectric tensor.

A fundamental gap can involve two distinct wave vectors, while a vertical transition uses the same wave vector for the electron and hole. Ordering the two energies also requires a common electronic reference. The [reference resolver](../kernel/01_foundations/07_quantum_records.py#L920-L945) distinguishes a scalar direct gap from a spinor fundamental gap. The [graph conversion](../kernel/01_foundations/04_graphs.py#L204-L209) maps `direct_gap` and `qp_direct_gap` to `direct_gap_ev` and `qp_direct_gap_ev`, respectively.

The [observation convention](../kernel/01_foundations/07_quantum_records.py#L562-L604) records the width used to evaluate a retarded spectrum. The fields `linear_retarded_eta_ev`, `bse_resonant_eta_ev` and `shg_retarded_eta_ev` give the corresponding widths in eV for the linear spectrum, excitonic resonances and incident photons, respectively. An explicit zero requests the intrinsic limit, while leaving a width unspecified preserves the absence of that information. Set `rpa_interband_only` when the reference excludes the intraband contribution.

### Ground and response files for sheets

The [Computational 2D Materials Database](https://2dhub.org/c2db/c2db.html) (C2DB) provides a setting where structural, elastic and optical data on a sheet can enter one calculation. In the sheet format the ground structure and the corresponding responses share a sample identifier. The [sheet reader](../kernel/17_interfaces/01_sheet_options.py#L225-L265) accepts an integrated `mixed-l1-l2-2d-v1` archive or a directory containing `ground_2d.h5`. Optional files include `responses.h5`, `mass_l1.h5` and `prototype_holdout.jsonl`. The mass partition supplies structures for pretraining and the ground file carries the mechanical properties of the sheet.

The [companion join](../kernel/17_interfaces/02_sheet_data.py#L127-L152) checks the `mixed-2d-response-v1` schema and compares `ground_row`, sample identifiers and supplied split information with the ground file. Each ground identifier consists of `c2db:` followed by the response identifier. The response file declares electronic, ionic and diagonal excitonic sheet polarizabilities in Å and the second-harmonic sheet response in nm² V⁻¹.

The independent prototype experiment uses the response mode with a protocol that fixes the partition by crystal prototype. Its index excludes the excitonic and second-harmonic tasks. A prototype score thus measures transfer of the remaining responses across crystal prototypes.

## Electronic bands and electron–phonon coupling

The [quantum reader](../kernel/01_foundations/07_quantum_records.py#L59-L155) accepts dense arrays and records with variable numbers of orbitals and wave vectors. The pointers `k_ptr`, `q_ptr` and `block_ptr` delimit the electronic mesh, phonon mesh and orbital blocks for an individual crystal. A block identifier contains two local primitive-cell atom indices and a lattice translation. Band indices refer to the orbital subspace and remain independent of the atom offset used for batching.

**Table 9. Electronic and electron–phonon coupling observations.** The second column gives the quantity compared during training. A complex scattering amplitude depends on the phases of the two electronic states. For nondegenerate states its squared magnitude is invariant under separate phase changes.

| HDF5 dataset | Training name | Physical quantity |
| --- | --- | --- |
| `electronic/H_realspace`, `electronic/S_realspace` | `hamiltonian_realspace_ev`, `overlap_realspace` | Hamiltonian in eV and dimensionless overlap in a common orbital basis |
| `electronic/eigenvalues` | `band_eigenvalues_ev` | Band energies in eV on the supplied wave vectors |
| `electronic/band_gap_ev`, `electronic/direct_gap_ev` | `band_gap_ev`, `band_direct_gap_ev` | Fundamental and direct band gaps |
| `epc/phonon_freq_mev` | `phonon_freq_mev` | Mode energies in meV at each phonon wave vector |
| `epc/g_mnnu` or `epc/g_mnnu_sq` | `epc_g_mev` | A coupling amplitude or its squared magnitude, with the corresponding unit declaration |
| `epc/linewidth_mev` | `electron_linewidth_mev` | Electronic linewidth in meV, optionally resolved by temperature |

A coupling dataset contains either `g_mnnu` or `g_mnnu_sq` with an explicit `unit`. The [conversion](../kernel/01_foundations/07_quantum_records.py#L762-L793) accepts eV or meV for amplitudes and the corresponding squared units for squared magnitudes. The comparison uses magnitudes in meV. Declare `total` for the full interaction and `short` for a reference with the long-range dipolar part removed.

The [scattering convention](INTERFACES.md#electronic-bands-phonons-and-scattering) identifies the final and initial band axes. At finite phonon wave vector the two electronic states generally have different crystal momenta, so interchanging these axes changes the transition. A linewidth declared as a full width at half maximum (`FWHM`) is twice the half-width used internally.

For $`n`$ atoms at $`Q`$ phonon wave vectors, the optional [mass-weighted short-range operator](../kernel/01_foundations/07_quantum_records.py#L488-L520) `epc/dynamical_short` has shape `(Q, 3n, 3n, 2)`. Declare `unit="eV/angstrom^2/amu"`, `range="short"`, `bloch_gauge="cell"` and the positive `epc_ewald` value or `epc_range_tensor` used for separation. The mask selects an entire matrix at each wave vector, thereby constraining the curvature of the fitted energy in a particular displacement pattern. The [band and scattering model](QUANTUM_BAND_AND_EPC.md) obtains its vibrational modes from its own dynamical matrix during inference.

### Optional wavefunction alignment

[Wavefunction alignment](TRAINING_AND_VALIDATION.md#wavefunction-alignment-objective) pairs real `labels/orbital_hamiltonian` matrices in eV with dimensionless `labels/orbital_eigenvectors`. The same row selection applies to both matrices on each active row. Their common shape is $`K\times K`$, with the file-wide `wavefunction_dim` declared or [inferred from the arrays](../kernel/01_foundations/05_schema.py#L282-L300).

The [eigensystem check](../kernel/01_foundations/05_schema.py#L209-L280) requires two finite matrices and a symmetric Hamiltonian diagonalized by the orthonormal columns of the second matrix. Preserve the orbital orientation, order, subspace, phases, spin channel, wave vector, energy zero and method across observations. A nearly degenerate subspace requires alignment as a whole before comparing individual eigenvectors.

Table 9 specifies the electronic block schema for rotating orbitals, nonorthogonal bases and variable band counts.

## Validation commands

The [argon example](TRAINING_AND_VALIDATION.md#a-complete-calculation-on-a-small-dataset) produces `build/cluster-example/clusters.extxyz` and `model.pt`. Each of the twelve structures contains four argon atoms, giving 48 entries in each packed atomic array. The example preserves the association between the energy, forces and physical parent when writing each structure to the new file. The tutorial already writes `argon.h5` with the standard converter. The following example constructs `argon-manual.h5` from the same frames to illustrate the archive layout.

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

with h5py.File(root / "argon-manual.h5", "x") as f:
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

The [summary](../Datasets_Preparation.py#L4627-L4653) and [validator](../Datasets_Preparation.py#L4233-L4584) inspect structure sizes, nonempty atom slices, finite active labels and the assignment of groups and response families. Depending on the available targets, they also examine charge sums, active spin norms, periodicity, stress symmetry and piezoelectric strain axes. The following evaluation selects the two test structures with the same checkpoint used for the extended XYZ file.

```bash
run="$PWD/build/cluster-example"
python3 Datasets_Preparation.py dataset-summary "$run/argon-manual.h5"
python3 Datasets_Preparation.py dataset-validate "$run/argon-manual.h5"
python3 E3_miu_GNN.py evaluate "$run/model.pt" "$run/argon-manual.h5" \
  --device cpu --mode base --split test --output "$run/hdf5-test.json"
```

For these two structures the reference CPU calculation gives identical energy and force metrics in both formats. The comparison uses the complete numerical record for each observable, including the number of measurements entering its mean error. Run it after the extended XYZ evaluation has written `test.json`.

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

The [extended XYZ converter](../Datasets_Preparation.py#L701-L728) preserves the eight training, two validation and two test structures in the argon example. Each metadata column contains one entry per structure. The converter uses the stable hash for groups with no assigned partition.

```bash
python3 Datasets_Preparation.py dataset-extxyz "$run/clusters.extxyz" "$run/converted.h5"
python3 Datasets_Preparation.py dataset-validate "$run/converted.h5"
```

The [Python interface](../Datasets_Preparation.py#L676-L698) accepts either a sequence of structures in memory or an iterator over the frames of a trajectory. A prescribed spin direction or electric field can enter the energy calculation with zero regression weight for that quantity. This allows the field to vary across a series of structures with only dipoles as training targets.

Use `--resplit` to assign every group by the stable hash and ensure element coverage in training. For the argon example this choice places ten structures in training, one in validation and one in testing. Both members of any shared physical group would receive the same assignment.

```bash
python3 Datasets_Preparation.py dataset-extxyz "$run/clusters.extxyz" "$run/grouped.h5" --resplit
python3 Datasets_Preparation.py dataset-summary "$run/grouped.h5"
```

A composite archive with embedded Parquet shards can store its selected rows as packed HDF5 arrays. Set `COMPOSITE` to the path of the input file. The result retains the response records, packed atomic arrays and correspondence between the selected and original rows.

```bash
python3 Datasets_Preparation.py dataset-composite-pack-omat "$COMPOSITE" \
  --output build/packed.h5 --report build/packing.json
python3 Datasets_Preparation.py dataset-composite-validate build/packed.h5
```

For a local Neo collection, set `NEO_ROOT` to the directory containing `canonical/`. The [hierarchy audit](../Datasets_Preparation.py#L3786-L3907) checks whether each tier is nested in the next one in the supplied order. The composite validator also checks the embedded sources of a packed archive.

```bash
neo="${NEO_ROOT:?Set NEO_ROOT to the Neo data directory}/canonical"
python3 Datasets_Preparation.py dataset-tier-audit \
  --tier "tiny=$neo/neo_tiny_l1_l2_l3.h5" \
  --tier "small=$neo/neo_small_l1_l2_l3.h5" \
  --tier "standard=$neo/neo_mixed_l1_l2_l3.h5"
python3 Datasets_Preparation.py dataset-composite-validate "$neo/neo_se_l1_l2_l3.h5"
```

The [viewer builder](../Datasets_Preparation.py#L5337-L5599) exports tier and label counts together with a bounded selection of example structures. The training reader uses the complete physical arrays in the archive. The destination below keeps the resulting tables separate from the input collection.

```bash
python3 Datasets_Preparation.py dataset-viewer-build "$NEO_ROOT" \
  --output-directory build/neo-viewer
```

The [topology cache](../kernel/02_archives/02_topology.py#L3-L59) stores edge indices, edge counts and periodic shift dictionaries under `E3MU_GRAPH_CACHE_DIR`. Successive epochs can reuse the graph topology for an unchanged source, selection, cutoff and neighbor implementation. The loader continues to read the coordinates and observations from the source arrays.

## Redistribution boundary

The [project license](../LICENSE) governs the original software and documentation. For the data, the [source ledger](https://huggingface.co/datasets/FonaTech/E3-miu-GNN/blob/d1390bb8f484a4d1dee6ff1d6a762813c1e8548d/LICENSES_AND_ATTRIBUTION.md) and [release notice](../NOTICE.md#dataset-boundary) identify the terms of each component. The three restricted source identifiers are `BEC/H2O`, `BEC/MAPbI3` and `BEC/dimer`. The [Tiny inventory](../datasets/README.md) gives the population of each source in each partition, so a selection by source can preserve the original physical groups.
