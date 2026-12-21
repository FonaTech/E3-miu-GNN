# Charge and spin feedback in the atomic graph

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

Two atoms can have the same nearest neighbours and experience different electric potentials. The difference enters the local interaction through the charge and potential at each site. Magnetic order provides a second route through the alignment of adjacent spins. This exchange between physical descriptions gives [*miu* its meaning](WHY_E3_MIU_GNN.md).

![Charge equilibration and a spin Hamiltonian supply four scalar inputs to the graph. The model differentiates the resulting energy with respect to positions and spins.](assets/proposal/mixed-granularity-charge-spin-film.png)

*Electric and magnetic contributions to a common energy.* Charge equilibration (QEq) constrains the sum of the site charges. The magnetic branch calculates exchange, anisotropy and, when enabled, the Dzyaloshinskii–Moriya interaction (DMI). Feature-wise linear modulation (FiLM) returns scalar information from both branches to the graph.

## From a graph to its local fields

The [first evaluation](../kernel/11_energy/10_coupled_model.py) computes atomic features, local energies, site charges and magnetic observables for the active interactions. With feedback enabled, a site receives its previous charge $`q_i`$ and potential $`\phi_i`$, its squared spin length and a measure of neighbouring spin alignment. In the smooth-cutoff model the latter is

```math
m_i=\frac{\sum_j f_c(r_{ij})\,\mathbf S_i\cdot\mathbf S_j}
{\sqrt{1+\left(\sum_j f_c(r_{ij})\right)^2}} .
```

The cutoff $`f_c`$ reduces the contribution of a neighbour continuously as it leaves the interaction region. Earlier checkpoints with discrete neighbour counts use the arithmetic mean of the pairwise dot products.

Define $`b_c(x)=x/\sqrt{1+(x/c)^2}`$. In the internal units of the model, the four inputs are

```math
\mathbf c_i =
\left(
  a_i^{\mathrm{el}}\tanh q_i,\,
  a_i^{\mathrm{el}}\tanh(\phi_i/10),\,
  a_i^{\mathrm{mag}} b_4(\mathbf S_i\cdot\mathbf S_i),\,
  a_i^{\mathrm{mag}} b_4(m_i)
\right).
```

The activity factors $`a^{\mathrm{el}}`$ and $`a^{\mathrm{mag}}`$ select the electric and magnetic contributions for each structure. Reversing every spin leaves the two spin inputs unchanged. Their values also survive a reflection, since a pair of axial vectors contributes two determinant factors.

## Modulation of the atomic features

Each [interaction block](../kernel/03_backbone/06_propagation.py) maps the four inputs to three arrays $`g_s,h_s,g_t`$, one entry per feature channel. In an active block the scalar $`s`$ and each directional feature $`X`$ update as

```math
\begin{aligned}
s &\leftarrow \bigl(1+0.25\tanh g_s\bigr)s+b_5(h_s),\\
X &\leftarrow \bigl(1+0.25\tanh g_t\bigr)X,
\qquad X\in\{\mathbf v,\mathbf a,T^{(2)},T^{(3)}\}.
\end{aligned}
```

The directional gain is shared across the components and tensor orders of a channel. A rotation or reflection therefore commutes with modulation. When both mechanisms are inactive, the projected coefficients vanish and the features pass through unchanged.

## Feedback steps and residuals

Setting `enable_film=True` enables feedback when the calculation uses response terms and at least one relevant physical mechanism. After the initial evaluation, the model performs `max(1, coupling_iterations)` updates. The base configuration specifies two updates. Each updates the graph, local energy, charge distribution and magnetic observables.

The next charge input averages the previous input and the new solution with equal weights. With `periodic_charge_flow` active, the potential uses the same averaging rule. Other configurations use the latest potential. The model tracks changes in charge and magnetic moment for each structure. Their larger mean change gives `coupling_residual`. The number of updates stays fixed throughout a calculation.

The model retains the derivative path through the updates when evaluating forces, stress, dipoles and effective magnetic fields. Direct response fitting can truncate the gradient through earlier feedback states with `response_phantom_gradient`.

## Isolating the effect of spin alignment

The [four-site example](REPRODUCIBILITY.md#spin-and-displacement-reciprocity) holds all positions and the applied field fixed. Reversing the second spin preserves its length and changes its alignment with its neighbours. Reversing all four spins preserves every pairwise dot product.

The [model constructor](../kernel/11_energy/10_coupled_model.py#L26-L30) initializes the two spin columns of the modulation weights to zero. With fixed nonzero exchange and anisotropy parameters, reversing one spin changes the energy while the site charges stay fixed. A second calculation assigns nonzero coefficients only to the spin-alignment column of these two inputs. All other parameters remain the same.

| Site | Change in charge on reversing spin 2, in elementary charges |
| ---: | ---: |
| 1 | $`+4.08528\times10^{-6}`$ |
| 2 | $`+1.78337\times10^{-5}`$ |
| 3 | $`-1.01518\times10^{-5}`$ |
| 4 | $`-1.17672\times10^{-5}`$ |

The unrounded changes sum to $`4.61\times10^{-19}`$ elementary charges. With all spins reversed, the charges, forces and energy are unchanged and the effective magnetic fields reverse. The [test](../tests/test_euclidean_symmetry.py) uses double precision and the same total charge in every solve.

## Mechanical and magnetic response

The [energy function](../kernel/04_geometry/03_registry.py) combines short-range bonding, local charging, Coulomb interactions, dispersion, spin interactions and field response. Changing a spin can also change the local features. Both the explicit spin interaction and its effect on the other energy terms contribute to the effective field.

```math
\mathbf F_i=-\nabla_{\mathbf r_i}E_{\mathrm{tot}},
\qquad
\mathbf H^{\mathrm{eff}}_j=-\nabla_{\mathbf S_j}E_{\mathrm{tot}} .
```

For a twice continuously differentiable energy, the force response to a spin component equals the corresponding field response to a displacement. The [mixed derivative experiment](REPRODUCIBILITY.md#spin-and-displacement-reciprocity) probes this relation with independent central differences.

## Connections to response calculations

| Quantity from the energy calculation | Use in a subsequent calculation |
| --- | --- |
| Equilibrated charges | Charge-dependent dispersion coefficients and electric response |
| Ground-state energy curvature | Force constants, phonon modes and internal-strain relaxation |
| Atomic tensors and bond features | [Optical residues](OPTICAL_RESPONSE.md) and [real-space orbital matrices](QUANTUM_BAND_AND_EPC.md) |
| Static dielectric response and Born effective charges | Long-range part of polar electron–phonon scattering |

The [execution plan](ARCHITECTURE.md) makes these dependencies explicit. The [data interface](INTERFACES.md) distinguishes the activity of a physical mechanism from the availability of a reference label.
