# Euclidean symmetry and atomic messages

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

[Kernel index](../README.md) · [Repository map](../../docs/SOURCE_MAP.md) · [Single-file source](../../E3_miu_GNN.py)

The ranges refer to `E3_miu_GNN.py`. Each symbol links to its definition in the corresponding file.

| Source | Original lines | Contents |
| --- | ---: | --- |
| [`01_configuration.py`](01_configuration.py) | 9801–9989 | Model parameters, parity, interaction depth and optional response channels |
| [`02_tensor_bases.py`](02_tensor_bases.py) | 9990–10245 | Cartesian traceless bases and element embeddings |
| [`03_radial_filters.py`](03_radial_filters.py) | 10246–10437 | Smooth cutoffs, radial basis functions and bounded feature maps |
| [`04_legacy_block.py`](04_legacy_block.py) | 10438–10544 | Rotation-equivariant update for earlier checkpoints |
| [`05_interaction.py`](05_interaction.py) | 10545–10844 | Polar and axial messages, tensor contractions and invariant gates |
| [`06_propagation.py`](06_propagation.py) | 10845–11056 | Graph propagation, periodic shifts and feature-wise linear modulation |
| [`07_readout.py`](07_readout.py) | 11057–11138 | Atomic readouts, fourth-order elastic harmonics and charge per atom |

## Model parameters, parity, interaction depth and optional response channels

<details>
<summary>Definitions in 01_configuration.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`ModelConfig`](01_configuration.py#L4) | 9804 |
| [`ModelConfig.__post_init__`](01_configuration.py#L152) | 9952 |

</details>

## Cartesian traceless bases and element embeddings

<details>
<summary>Definitions in 02_tensor_bases.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_build_st_basis`](02_tensor_bases.py#L7) | 9996 |
| [`_build_st3_basis`](02_tensor_bases.py#L24) | 10013 |
| [`_safe_float`](02_tensor_bases.py#L80) | 10069 |
| [`_valence_electron_count_from_group`](02_tensor_bases.py#L89) | 10078 |
| [`_build_periodic_table_property_matrix`](02_tensor_bases.py#L101) | 10090 |
| [`PeriodicTableEmbedder`](02_tensor_bases.py#L198) | 10187 |
| [`PeriodicTableEmbedder.__init__`](02_tensor_bases.py#L210) | 10199 |
| [`PeriodicTableEmbedder.forward`](02_tensor_bases.py#L239) | 10228 |

</details>

## Smooth cutoffs, radial basis functions and bounded feature maps

<details>
<summary>Definitions in 03_radial_filters.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`CosineCutoff`](03_radial_filters.py#L3) | 10248 |
| [`CosineCutoff.__init__`](03_radial_filters.py#L5) | 10250 |
| [`CosineCutoff.forward`](03_radial_filters.py#L8) | 10253 |
| [`_c2_cutoff_unit`](03_radial_filters.py#L13) | 10258 |
| [`PolynomialCutoff`](03_radial_filters.py#L18) | 10263 |
| [`PolynomialCutoff.__init__`](03_radial_filters.py#L20) | 10265 |
| [`PolynomialCutoff.forward`](03_radial_filters.py#L24) | 10269 |
| [`GaussianRBF`](03_radial_filters.py#L28) | 10273 |
| [`GaussianRBF.__init__`](03_radial_filters.py#L30) | 10275 |
| [`GaussianRBF.forward`](03_radial_filters.py#L38) | 10283 |
| [`_smooth_positive_distance`](03_radial_filters.py#L43) | 10288 |
| [`_gaussian_centers`](03_radial_filters.py#L49) | 10294 |
| [`TrainableGaussianRBF`](03_radial_filters.py#L58) | 10303 |
| [`TrainableGaussianRBF.__init__`](03_radial_filters.py#L66) | 10311 |
| [`TrainableGaussianRBF.forward`](03_radial_filters.py#L79) | 10324 |
| [`BesselRBF`](03_radial_filters.py#L86) | 10331 |
| [`BesselRBF.__init__`](03_radial_filters.py#L96) | 10341 |
| [`BesselRBF.forward`](03_radial_filters.py#L109) | 10354 |
| [`_make_e3mu_rbf`](03_radial_filters.py#L115) | 10360 |
| [`_smooth_scalar_bound`](03_radial_filters.py#L136) | 10381 |
| [`_smooth_equivariant_bound`](03_radial_filters.py#L142) | 10387 |
| [`_equivariant_neighbor_average`](03_radial_filters.py#L156) | 10401 |
| [`_bloch_neighbour`](03_radial_filters.py#L169) | 10414 |
| [`_core_chunks`](03_radial_filters.py#L185) | 10430 |

</details>

## Rotation-equivariant update for earlier checkpoints

<details>
<summary>Definitions in 04_legacy_block.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FastEquivariantBlock`](04_legacy_block.py#L3) | 10440 |
| [`FastEquivariantBlock.__init__`](04_legacy_block.py#L13) | 10450 |
| [`FastEquivariantBlock.forward`](04_legacy_block.py#L34) | 10471 |
| [`FastEquivariantBlock._messages`](04_legacy_block.py#L50) | 10487 |

</details>

## Polar and axial messages, tensor contractions and invariant gates

<details>
<summary>Definitions in 05_interaction.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FastEquivariantBlockO3`](05_interaction.py#L3) | 10547 |
| [`FastEquivariantBlockO3.__init__`](05_interaction.py#L20) | 10564 |
| [`FastEquivariantBlockO3.forward`](05_interaction.py#L64) | 10608 |
| [`FastEquivariantBlockO3._messages`](05_interaction.py#L82) | 10626 |
| [`FastEquivariantBlockO3.update_sites`](05_interaction.py#L217) | 10761 |
| [`_eager_cpu_norm`](05_interaction.py#L275) | 10819 |
| [`_torch_bond_norm`](05_interaction.py#L282) | 10826 |

</details>

## Graph propagation, periodic shifts and feature-wise linear modulation

<details>
<summary>Definitions in 06_propagation.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`FastEquivariantCore`](06_propagation.py#L4) | 10848 |
| [`FastEquivariantCore.__init__`](06_propagation.py#L7) | 10851 |
| [`FastEquivariantCore.forward`](06_propagation.py#L22) | 10866 |
| [`FastEquivariantCore.forward_state`](06_propagation.py#L50) | 10894 |
| [`FastEquivariantCoreO3`](06_propagation.py#L56) | 10900 |
| [`FastEquivariantCoreO3.__init__`](06_propagation.py#L66) | 10910 |
| [`FastEquivariantCoreO3.forward`](06_propagation.py#L123) | 10967 |
| [`FastEquivariantCoreO3.forward_state`](06_propagation.py#L209) | 11053 |

</details>

## Atomic readouts, fourth-order elastic harmonics and charge per atom

<details>
<summary>Definitions in 07_readout.py</summary>

| Function, class or method | Original line |
| --- | ---: |
| [`_l1_core`](07_readout.py#L3) | 11059 |
| [`_l1_mlp`](07_readout.py#L14) | 11070 |
| [`_L1AuxiliaryReadout`](07_readout.py#L22) | 11078 |
| [`_l1_binding_readout`](07_readout.py#L28) | 11084 |
| [`_l1_elastic_readout`](07_readout.py#L32) | 11088 |
| [`_l1_rank4_elasticity`](07_readout.py#L44) | 11100 |
| [`_l1_charge_descriptor`](07_readout.py#L70) | 11126 |

</details>
