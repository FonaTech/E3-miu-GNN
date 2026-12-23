# Euclidean symmetry and atomic messages

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_configuration.py`](01_configuration.py) | 9894–10086 | Model parameters, parity, interaction depth and optional response channels |
| [`02_tensor_bases.py`](02_tensor_bases.py) | 10087–10342 | Cartesian traceless bases and element embeddings |
| [`03_radial_filters.py`](03_radial_filters.py) | 10343–10534 | Smooth cutoffs, radial basis functions and bounded feature maps |
| [`04_legacy_block.py`](04_legacy_block.py) | 10535–10641 | Rotation-equivariant update for earlier checkpoints |
| [`05_interaction.py`](05_interaction.py) | 10642–10941 | Polar and axial messages, tensor contractions and invariant gates |
| [`06_propagation.py`](06_propagation.py) | 10942–11153 | Graph propagation, periodic shifts and feature-wise linear modulation |
| [`07_readout.py`](07_readout.py) | 11154–11235 | Atomic readouts, fourth-order elastic harmonics and charge per atom |

## Model parameters, parity, interaction depth and optional response channels

<details>
<summary>Definitions in 01_configuration.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ModelConfig`](01_configuration.py#L4) | 9897 |
| [`ModelConfig.__post_init__`](01_configuration.py#L155) | 10048 |

</details>

## Cartesian traceless bases and element embeddings

<details>
<summary>Definitions in 02_tensor_bases.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_build_st_basis`](02_tensor_bases.py#L7) | 10093 |
| [`_build_st3_basis`](02_tensor_bases.py#L24) | 10110 |
| [`_safe_float`](02_tensor_bases.py#L80) | 10166 |
| [`_valence_electron_count_from_group`](02_tensor_bases.py#L89) | 10175 |
| [`_build_periodic_table_property_matrix`](02_tensor_bases.py#L101) | 10187 |
| [`PeriodicTableEmbedder`](02_tensor_bases.py#L198) | 10284 |
| [`PeriodicTableEmbedder.__init__`](02_tensor_bases.py#L210) | 10296 |
| [`PeriodicTableEmbedder.forward`](02_tensor_bases.py#L239) | 10325 |

</details>

## Smooth cutoffs, radial basis functions and bounded feature maps

<details>
<summary>Definitions in 03_radial_filters.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`CosineCutoff`](03_radial_filters.py#L3) | 10345 |
| [`CosineCutoff.__init__`](03_radial_filters.py#L5) | 10347 |
| [`CosineCutoff.forward`](03_radial_filters.py#L8) | 10350 |
| [`_c2_cutoff_unit`](03_radial_filters.py#L13) | 10355 |
| [`PolynomialCutoff`](03_radial_filters.py#L18) | 10360 |
| [`PolynomialCutoff.__init__`](03_radial_filters.py#L20) | 10362 |
| [`PolynomialCutoff.forward`](03_radial_filters.py#L24) | 10366 |
| [`GaussianRBF`](03_radial_filters.py#L28) | 10370 |
| [`GaussianRBF.__init__`](03_radial_filters.py#L30) | 10372 |
| [`GaussianRBF.forward`](03_radial_filters.py#L38) | 10380 |
| [`_smooth_positive_distance`](03_radial_filters.py#L43) | 10385 |
| [`_gaussian_centers`](03_radial_filters.py#L49) | 10391 |
| [`TrainableGaussianRBF`](03_radial_filters.py#L58) | 10400 |
| [`TrainableGaussianRBF.__init__`](03_radial_filters.py#L66) | 10408 |
| [`TrainableGaussianRBF.forward`](03_radial_filters.py#L79) | 10421 |
| [`BesselRBF`](03_radial_filters.py#L86) | 10428 |
| [`BesselRBF.__init__`](03_radial_filters.py#L96) | 10438 |
| [`BesselRBF.forward`](03_radial_filters.py#L109) | 10451 |
| [`_make_e3mu_rbf`](03_radial_filters.py#L115) | 10457 |
| [`_smooth_scalar_bound`](03_radial_filters.py#L136) | 10478 |
| [`_smooth_equivariant_bound`](03_radial_filters.py#L142) | 10484 |
| [`_equivariant_neighbor_average`](03_radial_filters.py#L156) | 10498 |
| [`_bloch_neighbour`](03_radial_filters.py#L169) | 10511 |
| [`_core_chunks`](03_radial_filters.py#L185) | 10527 |

</details>

## Rotation-equivariant update for earlier checkpoints

<details>
<summary>Definitions in 04_legacy_block.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FastEquivariantBlock`](04_legacy_block.py#L3) | 10537 |
| [`FastEquivariantBlock.__init__`](04_legacy_block.py#L13) | 10547 |
| [`FastEquivariantBlock.forward`](04_legacy_block.py#L34) | 10568 |
| [`FastEquivariantBlock._messages`](04_legacy_block.py#L50) | 10584 |

</details>

## Polar and axial messages, tensor contractions and invariant gates

<details>
<summary>Definitions in 05_interaction.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FastEquivariantBlockO3`](05_interaction.py#L3) | 10644 |
| [`FastEquivariantBlockO3.__init__`](05_interaction.py#L20) | 10661 |
| [`FastEquivariantBlockO3.forward`](05_interaction.py#L64) | 10705 |
| [`FastEquivariantBlockO3._messages`](05_interaction.py#L82) | 10723 |
| [`FastEquivariantBlockO3.update_sites`](05_interaction.py#L217) | 10858 |
| [`_eager_cpu_norm`](05_interaction.py#L275) | 10916 |
| [`_torch_bond_norm`](05_interaction.py#L282) | 10923 |

</details>

## Graph propagation, periodic shifts and feature-wise linear modulation

<details>
<summary>Definitions in 06_propagation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FastEquivariantCore`](06_propagation.py#L4) | 10945 |
| [`FastEquivariantCore.__init__`](06_propagation.py#L7) | 10948 |
| [`FastEquivariantCore.forward`](06_propagation.py#L22) | 10963 |
| [`FastEquivariantCore.forward_state`](06_propagation.py#L50) | 10991 |
| [`FastEquivariantCoreO3`](06_propagation.py#L56) | 10997 |
| [`FastEquivariantCoreO3.__init__`](06_propagation.py#L66) | 11007 |
| [`FastEquivariantCoreO3.forward`](06_propagation.py#L123) | 11064 |
| [`FastEquivariantCoreO3.forward_state`](06_propagation.py#L209) | 11150 |

</details>

## Atomic readouts, fourth-order elastic harmonics and charge per atom

<details>
<summary>Definitions in 07_readout.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_l1_core`](07_readout.py#L3) | 11156 |
| [`_l1_mlp`](07_readout.py#L14) | 11167 |
| [`_L1AuxiliaryReadout`](07_readout.py#L22) | 11175 |
| [`_l1_binding_readout`](07_readout.py#L28) | 11181 |
| [`_l1_elastic_readout`](07_readout.py#L32) | 11185 |
| [`_l1_rank4_elasticity`](07_readout.py#L44) | 11197 |
| [`_l1_charge_descriptor`](07_readout.py#L70) | 11223 |

</details>
