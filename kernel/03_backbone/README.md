# Euclidean symmetry and atomic messages

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_configuration.py`](01_configuration.py) | 9712–9900 | Model parameters, parity, interaction depth and optional response channels |
| [`02_tensor_bases.py`](02_tensor_bases.py) | 9901–10156 | Cartesian traceless bases and element embeddings |
| [`03_radial_filters.py`](03_radial_filters.py) | 10157–10348 | Smooth cutoffs, radial basis functions and bounded feature maps |
| [`04_legacy_block.py`](04_legacy_block.py) | 10349–10455 | Rotation-equivariant update for earlier checkpoints |
| [`05_interaction.py`](05_interaction.py) | 10456–10755 | Polar and axial messages, tensor contractions and invariant gates |
| [`06_propagation.py`](06_propagation.py) | 10756–10967 | Graph propagation, periodic shifts and feature-wise linear modulation |
| [`07_readout.py`](07_readout.py) | 10968–11049 | Atomic readouts, fourth-order elastic harmonics and charge per atom |

## Model parameters, parity, interaction depth and optional response channels

<details>
<summary>Definitions in 01_configuration.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ModelConfig`](01_configuration.py#L4) | 9715 |
| [`ModelConfig.__post_init__`](01_configuration.py#L152) | 9863 |

</details>

## Cartesian traceless bases and element embeddings

<details>
<summary>Definitions in 02_tensor_bases.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_build_st_basis`](02_tensor_bases.py#L7) | 9907 |
| [`_build_st3_basis`](02_tensor_bases.py#L24) | 9924 |
| [`_safe_float`](02_tensor_bases.py#L80) | 9980 |
| [`_valence_electron_count_from_group`](02_tensor_bases.py#L89) | 9989 |
| [`_build_periodic_table_property_matrix`](02_tensor_bases.py#L101) | 10001 |
| [`PeriodicTableEmbedder`](02_tensor_bases.py#L198) | 10098 |
| [`PeriodicTableEmbedder.__init__`](02_tensor_bases.py#L210) | 10110 |
| [`PeriodicTableEmbedder.forward`](02_tensor_bases.py#L239) | 10139 |

</details>

## Smooth cutoffs, radial basis functions and bounded feature maps

<details>
<summary>Definitions in 03_radial_filters.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`CosineCutoff`](03_radial_filters.py#L3) | 10159 |
| [`CosineCutoff.__init__`](03_radial_filters.py#L5) | 10161 |
| [`CosineCutoff.forward`](03_radial_filters.py#L8) | 10164 |
| [`_c2_cutoff_unit`](03_radial_filters.py#L13) | 10169 |
| [`PolynomialCutoff`](03_radial_filters.py#L18) | 10174 |
| [`PolynomialCutoff.__init__`](03_radial_filters.py#L20) | 10176 |
| [`PolynomialCutoff.forward`](03_radial_filters.py#L24) | 10180 |
| [`GaussianRBF`](03_radial_filters.py#L28) | 10184 |
| [`GaussianRBF.__init__`](03_radial_filters.py#L30) | 10186 |
| [`GaussianRBF.forward`](03_radial_filters.py#L38) | 10194 |
| [`_smooth_positive_distance`](03_radial_filters.py#L43) | 10199 |
| [`_gaussian_centers`](03_radial_filters.py#L49) | 10205 |
| [`TrainableGaussianRBF`](03_radial_filters.py#L58) | 10214 |
| [`TrainableGaussianRBF.__init__`](03_radial_filters.py#L66) | 10222 |
| [`TrainableGaussianRBF.forward`](03_radial_filters.py#L79) | 10235 |
| [`BesselRBF`](03_radial_filters.py#L86) | 10242 |
| [`BesselRBF.__init__`](03_radial_filters.py#L96) | 10252 |
| [`BesselRBF.forward`](03_radial_filters.py#L109) | 10265 |
| [`_make_e3mu_rbf`](03_radial_filters.py#L115) | 10271 |
| [`_smooth_scalar_bound`](03_radial_filters.py#L136) | 10292 |
| [`_smooth_equivariant_bound`](03_radial_filters.py#L142) | 10298 |
| [`_equivariant_neighbor_average`](03_radial_filters.py#L156) | 10312 |
| [`_bloch_neighbour`](03_radial_filters.py#L169) | 10325 |
| [`_core_chunks`](03_radial_filters.py#L185) | 10341 |

</details>

## Rotation-equivariant update for earlier checkpoints

<details>
<summary>Definitions in 04_legacy_block.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FastEquivariantBlock`](04_legacy_block.py#L3) | 10351 |
| [`FastEquivariantBlock.__init__`](04_legacy_block.py#L13) | 10361 |
| [`FastEquivariantBlock.forward`](04_legacy_block.py#L34) | 10382 |
| [`FastEquivariantBlock._messages`](04_legacy_block.py#L50) | 10398 |

</details>

## Polar and axial messages, tensor contractions and invariant gates

<details>
<summary>Definitions in 05_interaction.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FastEquivariantBlockO3`](05_interaction.py#L3) | 10458 |
| [`FastEquivariantBlockO3.__init__`](05_interaction.py#L20) | 10475 |
| [`FastEquivariantBlockO3.forward`](05_interaction.py#L64) | 10519 |
| [`FastEquivariantBlockO3._messages`](05_interaction.py#L82) | 10537 |
| [`FastEquivariantBlockO3.update_sites`](05_interaction.py#L217) | 10672 |
| [`_eager_cpu_norm`](05_interaction.py#L275) | 10730 |
| [`_torch_bond_norm`](05_interaction.py#L282) | 10737 |

</details>

## Graph propagation, periodic shifts and feature-wise linear modulation

<details>
<summary>Definitions in 06_propagation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FastEquivariantCore`](06_propagation.py#L4) | 10759 |
| [`FastEquivariantCore.__init__`](06_propagation.py#L7) | 10762 |
| [`FastEquivariantCore.forward`](06_propagation.py#L22) | 10777 |
| [`FastEquivariantCore.forward_state`](06_propagation.py#L50) | 10805 |
| [`FastEquivariantCoreO3`](06_propagation.py#L56) | 10811 |
| [`FastEquivariantCoreO3.__init__`](06_propagation.py#L66) | 10821 |
| [`FastEquivariantCoreO3.forward`](06_propagation.py#L123) | 10878 |
| [`FastEquivariantCoreO3.forward_state`](06_propagation.py#L209) | 10964 |

</details>

## Atomic readouts, fourth-order elastic harmonics and charge per atom

<details>
<summary>Definitions in 07_readout.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_l1_core`](07_readout.py#L3) | 10970 |
| [`_l1_mlp`](07_readout.py#L14) | 10981 |
| [`_L1AuxiliaryReadout`](07_readout.py#L22) | 10989 |
| [`_l1_binding_readout`](07_readout.py#L28) | 10995 |
| [`_l1_elastic_readout`](07_readout.py#L32) | 10999 |
| [`_l1_rank4_elasticity`](07_readout.py#L44) | 11011 |
| [`_l1_charge_descriptor`](07_readout.py#L70) | 11037 |

</details>
