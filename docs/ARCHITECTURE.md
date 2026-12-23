# Architecture of E3-miu-GNN

A bond at the surface of a crystal can have the same length and chemical composition as a bond in a molecule. Its contribution to the energy depends on the surrounding atoms and on how charge can move through that environment. E3-miu-GNN represents the immediate neighborhood by a graph, solves for electric interactions across the structure, and returns the resulting site potentials to the graph.

## Data flow

For a given arrangement of nuclei, the network assigns scalar, vector, and tensor features to each site. Both ends of a bond carry information about the surrounding material by the time the network constructs the orbital matrix connecting them. The same site features enter the energy of a spin pair, where a change in the relative orientation of the moments can modify the bond force.

![Four atomic environments enter a shared backbone that supplies energy, response and electron–phonon calculations.](assets/proposal/socket-v6-unified-backbone.png)

**Figure 1. Atomic features and physical observables in E3-miu-GNN.** The four planes represent different tensor fields on the same atoms. Charge and magnetic order modulate the subsequent atomic interactions, which determine the energy and its derivatives. Electronic transitions contribute to absorption, while the coupling of electronic states to vibrating ions transfers crystal momentum between electrons and phonons.

A **socket** specifies the inputs, outputs, parameters, and prerequisites of a physical calculation. Charge equilibration, for example, returns the partial charges that the dispersion model uses to interpolate its atomic reference data. Both operations contribute to the energy before differentiation. The orbital Hamiltonian supplies electronic states for optical and scattering calculations, so it belongs to the response stage.

The **backbone state** stores the atomic tensors, bond features, and geometry shared by the selected operations. This separation of the state from the calculation makes it possible to evaluate several optical spectra at a fixed geometry. The wave vectors, photon energies, and frequency resolution can then vary independently of the local graph.

## Component map

The [coupled model](../kernel/11_energy/10_coupled_model.py) extends `DualLayerFieldModel` and uses two groups of parameters named `ground` and `response`. The former generates the site tensors, while the latter adapts those tensors to predict the quantities entering the electric and dispersion energies. In particular, the charge solver receives the electronegativity and hardness associated with each site's current environment.

**Table 1. Objects that carry one structure through the calculation.** The implementation links identify the definitions that construct or transform each group of quantities.

| Operation | Definition | Information passed on |
| --- | --- | --- |
| Specify species, coordinates, cell and applied variables | [`Configuration`](../kernel/01_foundations/04_graphs.py#L79), [`ModelConfig`](../kernel/03_backbone/01_configuration.py#L4) | Structure, physical switches, dimensions and numerical conventions |
| Construct the graph and choose a periodic measure | [`AtomicData`](../kernel/01_foundations/04_graphs.py#L274), [`PeriodicGeometry`](../kernel/04_geometry/01_geometry.py) | Positions, shifted edges, graph indices and projectors |
| Propagate messages | [`FastEquivariantCoreO3`](../kernel/03_backbone/06_propagation.py#L56), [`FastEquivariantBlockO3`](../kernel/03_backbone/05_interaction.py#L3) | Parity-resolved tensors on atoms |
| Resolve bond features | [`EquivariantEdgeReadout`](../kernel/04_geometry/02_state.py), [`BackboneState`](../kernel/04_geometry/02_state.py#L4) | Aligned site, edge and image records |
| Read local energies | [`UniversalL1Potential`](../kernel/11_energy/01_potential.py#L186), `BackupGroundModel` | Atomic references, learned corrections and their graph sum |
| Read electric quantities | [`EquivariantAdapter`](../kernel/11_energy/01_potential.py#L378), [`BackupResponseModel`](../kernel/11_energy/01_potential.py#L436) | Site electronegativities, hardnesses, permanent dipoles and polarizabilities |
| Solve for charge and polarization | [`DifferentiableQEq`](../kernel/11_energy/03_electrostatics.py#L530), [`SelfConsistentPolarization`](../kernel/11_energy/04_polarization.py) | Constrained charges, induced dipoles, potentials and residuals |
| Evaluate dispersion and magnetism | [`D4DispersionLayer`](../kernel/11_energy/06_dispersion.py#L185), [`TimeReversalSpinHamiltonian`](../kernel/11_energy/07_magnetism.py#L19) | Dispersion energy, exchange, anisotropy and spin energy |
| Resolve the active calculation | [`SocketRegistry`](../kernel/04_geometry/03_registry.py#L216), [`_SocketPlan`](../kernel/04_geometry/03_registry.py#L174) | Order of energy, response and scattering operations |
| Differentiate the energy | [Geometry derivatives](../kernel/11_energy/02_derivatives.py#L631), [`CoupledForceConstants`](../kernel/09_hamiltonian/05_force_constants.py#L148) | Forces, stress, elastic curvature and vibrational response |

## Atomic representation

### Graph geometry

Each input structure specifies the atomic numbers, Cartesian positions, lattice vectors, and directions of periodic repetition. The two rows of `edge_index` pair the central atom $`i`$ with a neighbor $`j`$. The lattice translation $`\mathbf L_{ij}`$ selects the image of that neighbor in the [edge displacement](../kernel/03_backbone/06_propagation.py#L127-L135),

```math
\mathbf d_{ij}=\mathbf r_j+\mathbf L_{ij}-\mathbf r_i,
\qquad r_{ij}=\|\mathbf d_{ij}\|,
\qquad \mathbf u_{ij}=\mathbf d_{ij}/r_{ij}.
```

A primitive cell with one atom illustrates why a bond needs both indices and an image translation. Every neighbor has $`i=j`$, yet each nonzero lattice translation identifies a distinct displacement from the central site. The [graph builder](../kernel/01_foundations/04_graphs.py#L605) removes the zero-distance self-edge and retains translated images within the cutoff. It uses double-precision distances for isolated systems and the Atomic Simulation Environment or the optional MACE neighbor list for periodic cells.

The lattice rows marked as periodic span the subspace in which the energy responds to homogeneous deformation. A simulation cell for a monolayer may include a third vector to separate its images in the structure file. When only the two in-plane vectors repeat, their cross product determines both the sheet normal and the area used to normalize stress.

**Table 2. Geometry operators on the periodic subspace.** The projector $`P`$ selects the strain components that enter the [mechanical work](PHYSICS.md#mechanical-normalization). The unit vectors $`\hat u`$ and $`\hat n`$ denote the wire axis and sheet normal.

| Rank | Projector | Independent symmetric strains | Open electric directions |
| --- | --- | --- | --- |
| 0 | Zero | None | All three |
| 1 | $`\hat u\hat u^{\mathsf T}`$ | One axial strain | Transverse plane |
| 2 | $`I-\hat n\hat n^{\mathsf T}`$ | Two extensions and one shear | Sheet normal |
| 3 | $`I`$ | Three extensions and three shears | None |

### Radial filters and smooth neighborhoods

The [radial network](../kernel/03_backbone/03_radial_filters.py#L115) maps the distance of each bond to a coefficient for each contraction and channel. The default Gaussian basis has fixed centers and widths. Setting `rbf_type` to `"trainable_gaussian"` allows both to vary during fitting, while `"bessel"` selects a spherical Bessel basis.

For a bond of length $`r`$ within the cutoff $`r_c`$, let $`x=r/r_c`$. The [envelope](../kernel/03_backbone/03_radial_filters.py#L3-L27) multiplies every radial coefficient and vanishes outside the cutoff,

```math
\begin{aligned}
f_{\rm poly}(x)&=(1-x)^3(1+3x+6x^2),\\
f_{\rm cos}(x)&=\tfrac12[1+\cos(\pi x)].
\end{aligned}
```

At $`x=1`$ the polynomial and its first two derivatives vanish, allowing a bond to leave the graph continuously through the force-constant order. The cosine also reaches zero with zero slope, but its curvature changes discontinuously where the interaction ends.

An additional discontinuity can arise if the normalization of a neighborhood changes abruptly as one atom leaves it. In that case every surviving bond acquires a new weight at the same instant. The [current aggregation](../kernel/03_backbone/05_interaction.py#L205-L215) measures coordination by the sum of envelope values. For messages $`m_{ij}`$ that already include one envelope factor, the normalized sum is

```math
n_i=\sum_j f_c(r_{ij}/r_c),\qquad
\bar m_i=\frac{\sum_j m_{ij}}{\sqrt{1+n_i^2}} .
```

The denominator tends to unity in the isolated-atom limit and approaches the weighted coordination number in a dense neighborhood. The [copper shell calculation](../models/README.md#a-neighbor-shell-at-the-cutoff) measures the effect of the integer neighbor count used by the two revision 1 checkpoints.

### Element representation

The categorical encoder associates each element in the species table with a learned vector of scalar features. The [continuous encoder](../kernel/03_backbone/02_tensor_bases.py#L198) projects normalized elemental properties onto the same channels. Group and period encode shell filling, while electronegativity, first ionization energy, and electron affinity characterize charge transfer. The remaining inputs describe atomic radius, mass, and a valence estimate based on the periodic group.

The position of each element in the table also selects its reference energy in the local potential. Reordering the elements therefore requires permuting the rows of the embedding and the reference energies together. Optional noise and mixing during training act on the continuous descriptors and preserve the species indices of the graph.

### Tensor channels and inversion parity

A common translation of all atoms leaves each bond displacement unchanged. Under an orthogonal transformation $`R`$, a polar vector transforms as $`R\mathbf v`$ and an axial vector as $`\det(R)R\mathbf a`$. This distinction preserves the [Euclidean symmetry](WHY_E3_MIU_GNN.md#e3-specifies-the-spatial-symmetry) of the messages when a spatial reflection reverses the orientation of the coordinate frame.

At angular order two, the [Cartesian basis](../kernel/03_backbone/02_tensor_bases.py) assigns five components to the symmetric traceless part of a matrix. Symmetrization and removal of traces at order three leave seven independent components, all odd under inversion. The default state has $`1+3+3+5=12`$ components per channel, increasing to 19 when the third-order channel is active.

**Table 3. Independent components at $`N`$ sites with $`H`$ channels.** The suffixes `e` and `o` indicate even and odd parity under inversion.

| Field | Shape | Representation | Example of a source |
| --- | --- | --- | --- |
| `s` | N × H | Even scalar, 0e | Element identity or the projection of a polar vector on a bond |
| `v` | N × H × 3 | Polar vector, 1o | Unit bond direction |
| `a` | N × H × 3 | Axial vector, 1e | Cross product of polar vectors |
| `t2` | N × H × 5 | Even rank two, 2e | Symmetric traceless bond dyad |
| `t3` | N × H × 7 | Odd rank three, 3o | Traceless cubic direction when `e3mu_use_l3=True` |

A scalar message can carry directional information through the projection of a neighbor's tensor onto their common bond. With a separate set of radial weights in each channel, the contributions through angular order two are

```math
m^{(s)}_{ij}=
  w_0(r)s_j+w_1(r)\mathbf v_j\cdot\mathbf u_{ij}
  +w_2(r)T_j^{(2)}:(\mathbf u_{ij}\otimes\mathbf u_{ij}).
```

The optional third-order contraction adds a cubic projection by taking three contractions with the same bond direction. In the vector channels, crossing a polar feature with the bond direction produces an axial feature. Crossing an axial feature with the bond direction returns a polar vector.

The [site update](../kernel/03_backbone/05_interaction.py#L217) combines the incoming scalar and the aggregated scalar message with the squared norms of the tensors entering the block. The resulting coefficients multiply all Cartesian components of each directional feature by the same amount. Two learned mixtures of the polar features provide a further axial contribution through their cross product at each site.

### A bend at fixed bond lengths

With two central bonds of equal length, changing the angle alters the relative direction of the two messages while preserving their radial coefficients. At a straight angle the polar vectors from equivalent neighbors cancel, whereas their rank-two dyads reinforce one another. The [angular sweep](WHY_E3_MIU_GNN.md#local-geometry-in-e3-miu-gnn-nequip-and-mace) isolates the transfer of both signals to the scalar features.

The order of the updates determines when the energy can respond to a given feature. At initialization, only the species scalars have nonzero values. The first block can generate polar features along bonds, but the axial update requires an existing polar or axial input. As a result the first axial features appear in the second block, after that block has already read the incoming squared norms.

**Table 4. Earliest paths to the local scalar energy.** The graph has scalar inputs, no auxiliary energy terms, and the usual scalar site readout. Each row refers to the end of an interaction block.

| Block | New information available to a directional readout | Information available in the updated scalars |
| --- | --- | --- |
| First | Polar vectors, bond quadrupoles, and optional cubic moments | Chemical identity and radial coordination |
| Second | Cross products of neighboring directions and of polar mixtures at a site | Projections on bonds and norms of first-block tensors |
| Third | Transport of the second-block axial features into polar messages | Squared norms of the second-block axial features and correlations across adjacent bonds |

An axial readout at the end of two interactions can already enter antisymmetric exchange. For a scalar energy on a graph containing only the three consecutive bonds of a four-atom chain, the third interaction opens a path sensitive to torsion. Longer cutoffs can also reveal a torsion directly through a changing end-to-end distance. The [ethanol calculations](BENCHMARKS.md#torsional-torque-in-ethanol) vary depth and cutoff separately to distinguish these mechanisms.

### Bond features and exchange of endpoints

Two discrete operations act on a directed bond. Inverting the entire specimen transforms each tensor according to its spatial parity and preserves the site labels. Reversing the bond exchanges the endpoint indices and changes the sign of the image translation. For instance, the difference $`s_j-s_i`$ is even under spatial inversion and odd under reversal of the bond.

The [edge readout](../kernel/04_geometry/02_state.py#L139-L166) constructs bond features using the endpoint tensors, radial functions, and bond direction. Its [reverse-edge map](../kernel/04_geometry/02_state.py#L168-L211) pairs integer lattice offsets so that Cartesian displacements remain differentiable when the lattice deforms. The two options `e3mu_use_parity` and `enable_parity_split` control the spatial and endpoint symmetries, respectively.

The distinction matters for an interface with a polar axis. Two sites related by lattice translation can carry the same polar feature $`\mathbf p`$. Their difference vanishes, but the cross product $`\mathbf p\times\mathbf u_{ij}`$ still defines an axial vector that reverses sign on exchanging the sites. This is the bond contribution to the [Dzyaloshinskii–Moriya interaction](PHYSICS.md#dzyaloshinskiimoriya-interaction).

## Energy head

For a structure $`g`$ with one reference convention, the [local potential](../kernel/11_energy/01_potential.py#L263) sums a chemical reference $`b_{z_i}`$ and learned contributions at each site,

```math
U_{\rm short}=\sum_i\left[b_{z_i}+f_\theta(s_i+c_g)+p_i\right].
```

The scalar readout $`f_\theta`$ takes the final site features $`s_i`$ and a correction $`c_g`$ shared by atoms in the same graph. When charge conditioning is active, $`c_g`$ is the projection of the [intensive descriptor](../kernel/03_backbone/07_readout.py#L70) $`(Q_g/N_g,1)`$. Replicating a charged unit cell multiplies both its charge and its atom count by the number of copies. Each copy then receives the same shift to its input features as the original cell.

A positive `pes_moment_cutoff` adds the term $`p_i`$ through [neighbor moments](../kernel/11_energy/01_potential.py#L67-L101) formed in different radial channels. Their contractions allow one radial shell to influence how a second shell contributes to the site energy. This term has its own spatial range, which must be included when interpreting a change of interaction depth.

The [reference fit](../kernel/01_foundations/04_graphs.py#L773) estimates one energy per element using the composition matrix of the training set. If every structure has the same stoichiometry, only the corresponding linear combination of atomic reference energies is identifiable. Regularization then selects a particular set of reference coefficients. The [multisource fit](MULTISOURCE_AND_CALIBRATION.md) also estimates the offsets between archives, which shift energies at fixed composition and leave the forces unchanged.

## Response representation

The [response adapter](../kernel/11_energy/01_potential.py#L378) initially passes the atomic features unchanged to the readouts for electronegativity, hardness, charge, and atomic response. Its scalar coefficients weight the polar vectors that contribute to the permanent site dipole and the quadrupoles that determine polarizability anisotropy. A [bound on the anisotropy](PHYSICS.md#two-tensor-constructions) preserves a positive polarizability in every direction.

When charge equilibration is active, the constrained energy minimum determines the partial charges of the atoms in each structure. In a molecule the charge displacement relative to the chosen origin contributes directly to the dipole. In a crystal the [polarization branch](PHYSICS.md#electric-work-in-a-periodic-cell) also specifies which site displacements couple to the electric field. Translating an atom by a lattice vector requires carrying its reference origin through the same translation.

A matrix prediction also depends on the frame in which its rows and columns are defined. A change of orbital basis, for example, rotates the electronic matrix even when the physical crystal remains fixed.

**Table 5. Matrix elements and their physical frames.** The orbital and spin readouts use different transformation laws for the axes of a matrix.

| Matrix | Basis and source | Observable |
| --- | --- | --- |
| Magnetic anisotropy | Cartesian spin components at a site, [magnetic layer](../kernel/11_energy/07_magnetism.py#L19) | Orientation-dependent energy and effective field |
| [Aligned electronic Hamiltonian](PHYSICS.md#wavefunction-alignment-and-electronic-hamiltonian) | Fixed orbital subspace per graph, [`WavefunctionHamiltonianHead`](../kernel/11_energy/07_magnetism.py#L152) | Diagonal shifts and orbital mixing in a reference eigenbasis |
| Band Hamiltonian and overlap | Site-centered orbitals on translated cells, [`BandHamiltonianSocket`](../kernel/09_hamiltonian/03_band_socket.py#L3) | Bloch states, transitions and displacement matrix elements |

The [band Hamiltonian](QUANTUM_BAND_AND_EPC.md#angular-momentum-and-the-orbital-frame) rotates the orbital blocks with the local environment. Each block retains the lattice translation of its bond until the Bloch sum applies the phase for the requested wave vector.

## Mixed-granularity feedback

The first atomic calculation gives the local environment used to estimate the charge and potential on each atom. Feature-wise linear modulation (FiLM) then uses these two scalars and two spin invariants to change the messages entering the next calculation. The [magnetic inputs](../kernel/11_energy/10_coupled_model.py) are the squared spin length and a cutoff-weighted sum of pair alignments divided by $`\sqrt{1+n_i^2}`$, where $`n_i`$ is the sum of cutoff weights. Reversing all spins preserves both inputs, while rotating one spin changes its alignment with the neighboring moments.

Each interaction maps the four [conditioning variables](PHYSICS.md#scalar-conditioning-of-directional-features) to a gain and a shift for the scalars and a gain for directional features. Applying the same gain to every component of a tensor preserves its transformation law. A direction-independent additive shift is possible only in the scalar channel. The gain lies between 0.75 and 1.25, and inactive sites retain their original features.

**Table 6. Charge inputs in the default two-update calculation.** The superscript labels the solution obtained at each pass. The table uses `film_zero_field=True` and `periodic_charge_flow=True`, with identical mixing for the site potential.

| Pass | Charge supplied to the modulation | Charge obtained | Subsequent use |
| --- | --- | --- | --- |
| Initial | Zero descriptor | $`q^{(0)}`$ | First feedback input |
| First update | $`q^{(0)}`$ | $`q^{(1)}`$ | Equal-weight mixture with the initial input |
| Second update | $`(q^{(0)}+q^{(1)})/2`$ | $`q^{(2)}`$ | Reference for induction and dispersion |

The final electric calculation applies the requested field to the environment established by these passes. The [outer residual](PHYSICS.md#finite-feedback-and-response) compares the latest charges with the mixed input to the last update. In the default two-step calculation that input is the mean of the initial charges and the first updated charges. The inner solver residual measures stationarity at fixed features. Physical derivatives include the dependence of each new environment on the preceding charges.

## Execution by physical dependency

The [registry](../kernel/11_energy/01_potential.py) assigns eleven selectable calculations to three stages according to the quantities each calculation consumes. The [execution plan](../kernel/04_geometry/03_registry.py#L174) adds `polarization_deq` as an internal operation for the induced dipoles that share the static electric interface.

**Table 7. Physical calculations registered in Socket-v6.** The stage identifies when the inputs become available within a forward calculation.

| Stage | Socket | Physical operation | Implementation |
| --- | --- | --- | --- |
| Energy | `pes_core` | Local bonding energy, stress and areal binding | [PESCoreSocket](../kernel/04_geometry/05_energy_sockets.py) |
| Energy | `electrostatics_qeq` | Constrained charge distribution and electrostatic energy | [ElectrostaticsQEqSocket](../kernel/04_geometry/05_energy_sockets.py) |
| Energy | `d4_dispersion` | Charge-dependent dispersion for isolated and periodic systems | [D4DispersionSocket](../kernel/04_geometry/05_energy_sockets.py) |
| Energy | `spin_hamiltonian` | Exchange, single-ion anisotropy and spin–orbit interactions | [SpinHamiltonianSocket](../kernel/05_response/06_response_sockets.py) |
| Response | `elastic_mechanics` | Elastic stiffness and internal relaxation | [ElasticMechanicsSocket](../kernel/04_geometry/05_energy_sockets.py) |
| Response | `static_em` | Dipole and static electronic and ionic response | [StaticEMSocket](../kernel/04_geometry/05_energy_sockets.py) |
| Response | `band_hamiltonian` | Hamiltonian and overlap blocks, Bloch bands and transition amplitudes | [BandHamiltonianSocket](../kernel/09_hamiltonian/03_band_socket.py) |
| Response | `linear_optics_rpa` | Independent-particle and screened optical spectra | [LinearOpticsRPASocket](../kernel/05_response/06_response_sockets.py) |
| Response | `exciton_bse` | Bound resonances and the electron–hole continuum | [ExcitonBSESocket](../kernel/05_response/06_response_sockets.py) |
| Response | `nonlinear_shg` | Symmetry-adapted second-harmonic response | [NonlinearSHGSocket](../kernel/05_response/06_response_sockets.py) |
| Scattering | `epc_socket` | Electron–phonon matrix elements and linewidths | [ElectronPhononSocket](../kernel/05_response/06_response_sockets.py) |

Dispersion needs site charges, which the plan obtains from the `electrostatics_qeq` stage. In the mixed calculation, that stage uses equilibrated charges when the solver runs. Otherwise the atomic readout supplies charges shifted by a common amount to impose the requested total.

Some dependencies specify only the order of two active operations. With induction and dispersion both selected, the induced moments are computed first. Electronic bands likewise take precedence over the static response when the two share an electronic reference.

This distinction becomes important in the polar scattering calculation. A request for `epc_socket` activates `band_hamiltonian` for the electronic states and `static_em` for the electrical response. A separate request for optical absorption can use the same band states, or it can start with the transition energies and weights predicted by the atomic model.

![Source lines in the kernel by topic, with a matrix distinguishing required dependencies and optional ordering.](assets/generated/kernel-architecture-scale.png)

**Figure 2. Code and physical dependencies.** **a**, Source lines in each of the seventeen topics defined by the [source index](../kernel/README.md). **b**, Each row reads the inputs identified by its columns. Required inputs must already be available or computed within the stage. Conditional entries impose an order only when both operations run. The separate induction step accounts for the twelfth row.

### Inspecting a calculation

A saved model exposes its registry independently of the operations selected for a particular structure. The following example reads the two required inputs of the scattering calculation and the order of the dispersion calculation from a checkpoint.

```python
from pathlib import Path
from E3_miu_GNN import MixedGranularityE3GNN

path = Path("models/base model with E-MAE 0.43eV_atoms.pt")
model = MixedGranularityE3GNN.load(path)
plan = {name: (stage, parents)
        for name, stage, parents in model.sockets.plan().spec}
print(plan["epc_socket"])
print(plan["d4_dispersion"])
```

The first entry gives stage 3 and the pair `("band_hamiltonian", "static_em")`. The second gives stage 1 and `("electrostatics_qeq",)`. The [base potential](../models/README.md) used in the example evaluates the local energy when called through the calculator in automatic mode.

### Availability, selection and supervision

The [state resolver](../kernel/04_geometry/03_registry.py#L278) compares the requested calculations with available implementations and the periodic dimensions declared by the data manifest. A matching operation receives `AUTO_ACTIVE`, while `OPTIONAL_COMPAT` identifies an unselected operation or one outside the current domains. The status `UNAVAILABLE` records the absence of an implementation in the current model.

A property can enter a calculation as an intermediate variable even when the training archive contains no observations of it. An energy label, for example, supplies a gradient to a charge solver through the charge dependence of dispersion. The [observation mask](DATASETS.md) controls direct supervision of the charges independently of that energy gradient.

### Configuration dependencies

**Table 8. Configuration choices that change the physical inputs or tensor representation.** The [model parameters](API.md) specify the corresponding defaults.

| Objective | Configuration and required information |
| --- | --- |
| Spatial inversion and higher angular order | `e3mu_use_parity=True` selects the parity-resolved core. `e3mu_use_l3=True` adds rank three. [`FastEquivariantCore`](../kernel/03_backbone/06_propagation.py#L4) retains the earlier proper-rotation implementation for compatible weights. |
| Constrained electrostatics | `enable_qeq` or `enable_pme` constructs a charge solver. Geometry, the periodic response mode and the selected kernel fix its image sum. |
| Induction and dispersion | `enable_deq` constructs the induced-dipole solver. `enable_d4` selects dispersion with charge input. The molecular calculation uses the [D4 dependencies](PHYSICS.md#dft-d4-dispersion). |
| Magnetic order | `enable_spin` constructs the spin layer. `enable_dmi` includes the Dzyaloshinskii–Moriya term with the parity-aware core. Noncollinear information distinguishes antisymmetric exchange from isotropic exchange. |
| Feedback | `enable_film` requires the parity-aware core. Electric or magnetic activity supplies the conditioning. |
| Electronic matrices | The orbital basis and image convention determine the band blocks. Selecting the band model enables the directed-edge split. |
| Collective spectra | `linear_optics_rpa` supplies the common spectral calculation for `exciton_bse` and `nonlinear_shg`. Each spectrum uses its own requested frequency grid. |

The [training stages](../kernel/11_energy/10_coupled_model.py#L110-L135) control eligibility for optimization independently of the dependency order in Table 7. Base includes local energy, charge, dispersion, elastic, and magnetic modules. Response extends this set to fields, optics, bands, and scattering, while Joint selects the full registry. The [training schedule](TRAINING_AND_VALIDATION.md#choosing-a-training-mode) then determines the parameter groups that receive updates and the terms that contribute to each loss.

## A single energy for forces and effective fields

A change in one atomic position affects the short-range environment, the charge distribution, and the exchange interactions of nearby spins. The [energy function](../kernel/04_geometry/03_registry.py#L196) collects these contributions before taking any force or field derivative,

```math
U=U_{\rm short}+U_{q,\rm site}+U_{q,\rm Coul}
  +U_{\rm disp}+U_{\rm spin}+U_{\rm resp}.
```

The local charge term includes the work of the external field on the equilibrated charges in the selected electric branch. The response term contains the work on permanent dipoles and the energy of induction, together with permanent pair interactions when enabled. A linearly induced moment grows as the field is switched on, giving the factor of one half in its [stationary energy](PHYSICS.md#permanent-and-induced-dipoles).

### Energy and derivative order

Each additional physical perturbation introduces one more derivative in an energy-based fit. A force observation requires differentiating once in position and then in the model parameters. Fitting the response of that force to a displacement requires two position derivatives before the parameter derivative.

**Table 9. Perturbations of the common energy.** The derivative order applies to observables evaluated by energy differentiation. Direct tensor readouts have a separate parameter dependence.

| Variation of the state | Quantity obtained | Derivative used in fitting |
| --- | --- | --- |
| Displacement | Negative position gradient, the atomic force | Mixed position–parameter derivative |
| Symmetric strain | Energy gradient divided by the periodic measure | Strain–parameter derivative |
| Cartesian spin | Negative spin gradient, the effective field | Spin–parameter derivative |
| Homogeneous electric field | Negative field gradient, the dipole | Field–parameter derivative |
| Two displacements | Force constants | Parameter derivative of an energy Hessian |
| Displacement and electric field | Born effective charge on the selected electric branch | Derivative of the mixed response |
| Internal displacement and strain | Coupling for the [relaxed stiffness](PHYSICS.md#elastic-symmetry-and-internal-stability) | A projected linear solve for the internal displacement |

For a trial displacement $`u`$, the [internal relaxation solver](PHYSICS.md#internal-relaxation-elasticity-and-the-dielectric-response) computes the action $`Ku`$ of the force-constant matrix. The corresponding force change is $`-Ku`$, so each iteration needs only the Hessian–vector product along the current search direction.

### Output contract

The native forward calculation groups graph energies, atom-resolved contributions, and derivatives under distinct keys. In particular, `energy_pme` identifies the Coulomb contribution for every electrostatic boundary condition, including direct interactions in a molecule.

**Table 10. Native model outputs.** The [interface conventions](INTERFACES.md) specify units, signs, and tensor ordering for external callers.

| Population | Principal keys | Interpretation |
| --- | --- | --- |
| Graph energy | `energy`, `energy_short`, `energy_qeq`, `energy_pme`, `energy_d4`, `energy_spin`, `energy_response` | Total and six additive terms |
| Atoms and cells | `forces`, `stress`, `stress_sheet`, `stress_wire`, `stress_l1`, `stress_l2`, `stress_l3`, `stress_dispersion` | Derivatives and requested component stresses |
| Electric response | `charges`, `atomic_dipoles`, `induced_dipoles`, `dipole`, `atomic_polarizability`, `polarizability`, `bec`, `piezoelectric` | Site charges and moments, graph dipole, field and displacement derivatives |
| Dispersion and magnetic interaction | `c6`, `spin_pair_index`, `Jij`, `Di`, `DMIij` | Dispersion diagnostics, bond labels, site anisotropy and pair couplings |
| Magnetic response | `magnetic_moments`, `effective_field`, `magnetoelastic_stress` | Predicted moments, energy gradients and a same-geometry stress difference with `reference_spins` |
| Mechanics | `elastic_tensor`, `elastic_voigt`, `stiffness_sheet`, `binding_energy_areal` | Cartesian and reduced stiffnesses, areal binding readout |
| Electronic observables | `orbital_hamiltonian`, active band and optical outputs | [Matrix conventions](QUANTUM_BAND_AND_EPC.md) and [spectral grids](OPTICAL_RESPONSE.md) |

The electric activity fields gate contributions to the energy. They can equal one for a direct charge or polarizability readout as well as for a collective solve. The model configuration and active sockets identify which operator supplied the result. Observation masks independently control the reference terms in the loss. A known spin configuration can therefore affect the predicted energy even when the archive has no target for the magnetic moment. The [evaluation interface](API.md#dataset-evaluation) returns the observed component count for each metric.

## Electronic and vibrational states

The orbital readout supplies the real-space Hamiltonian and overlap blocks needed for two different experiments. In an optical calculation the transition energy and velocity matrix element determine how much light an occupied state can absorb. The integration samples the Brillouin zone because a transition far from the plotted band path can carry substantial oscillator strength.

A scattering calculation couples two electronic states to a displacement pattern of the lattice. The short-range vertex differentiates the Hamiltonian and the overlap, while the polar contribution uses the electric field generated by the same mode. A [normal dipole in a sheet](QUANTUM_BAND_AND_EPC.md#normal-dipoles-in-a-sheet) can change the restoring force even when the potential at a symmetry plane vanishes.

The choice of phonon energy determines which interactions contribute to that restoring force. The default `short_polar` calculation combines short-range force constants with explicit polar terms, while `coupled_exact` differentiates the active coupled energy in a commensurate cell. The [electronic and vibrational calculation](QUANTUM_BAND_AND_EPC.md#short-range-and-coupled-derivatives) specifies the associated electrical conditions and the normalization of each mode.

## Source organization and execution

The [executable kernel](../E3_miu_GNN.py) and the [source tree](SOURCE_MAP.md#kernel-directory-tree) contain the same definitions in the same order. Each entry in Table 1 links a physical operation to the part of the source that supplies its tensors to the next calculation.

[PyTorch and Apple MLX](MLX_BACKEND_AND_PARITY.md) evaluate the same physical operations with a common parameter set. The MLX path sends parameter derivatives to the optimizer through a vector–Jacobian product. For a force loss, this product contracts the Jacobian of the predicted forces with the loss derivative for each component. Agreement between the resulting gradients tests this weighted combination of responses.

### Checkpoint boundary

A native checkpoint stores the model configuration, ordered element numbers, atomic references, and learned parameters together with the active calculations and gap calibration. The [loader](../kernel/11_energy/09_checkpoints.py) uses the recorded physics revision to interpret neighborhood normalization and electrostatic conventions. The [band](../kernel/09_hamiltonian/03_band_socket.py#L106-L116) and [optical](../kernel/05_response/04_optical_kernel.py#L93-L103) modules also carry versions for the orbital environments and the construction of screened spectra.

The [model cards](../models/README.md) record which outputs were supervised in the distributed base potentials and which inference mode recovers the fitted energy. Paired perturbations use a single instance of the loaded model to keep its parameters fixed between evaluations. The resulting energy difference then measures the response to the imposed change of geometry, spin, or electric field.
