# Architecture of E3-miu-GNN

**Yufeng Zhan and Guohua Hu**

A pair of neighboring atoms can have almost the same bond geometry in a molecule and at the surface of a crystal. The surrounding charge distribution and the boundary conditions differ. E3-miu-GNN uses one graph to represent local bonding and a separate description of periodicity to evaluate fields, strain and collective response.

[Physical background](SCIENTIFIC_BACKGROUND.md) · [Origin of the name](WHY_E3_MIU_GNN.md) · [Source map](SOURCE_MAP.md) · [Python interface](API.md)

## Data flow

Follow the gold site from the structure into the four planes of the shared backbone. Its species and neighbors determine a scalar, a polar vector, an axial vector and a traceless second-rank tensor for each hidden channel. A reflection distinguishes the two kinds of vector. A change in electric boundary conditions can leave the graph unchanged while altering the charges that return along the gold loop.

![Four atomic environments enter a shared backbone that supplies energy, response and electron–phonon calculations.](assets/proposal/socket-v6-unified-backbone.png)

*Shared representation across dimensions.* The planes depict different features at the same atomic sites. The gold path carries a bounded update from the charge and spin calculations. The upper branch supplies forces. The middle branch supplies electronic bands and optical spectra. The lower branch combines electronic states, dielectric response and lattice vibrations in a scattering amplitude. [Vector figure](assets/publication/pdf/Figures/socket-v6-unified-backbone.pdf)

The stages on the right follow the dependencies of a physical calculation. The spin Hamiltonian enters the energy stage because differentiating the exchange energy contributes to the force. The electronic band Hamiltonian enters the response stage, where its eigenvalues describe one-electron states relative to a specified reference energy.

A **socket** binds a physical calculation to its inputs, outputs, configuration and required predecessors. An example is `d4_dispersion`, which reads charges from `electrostatics_qeq`. A **state** holds the atomic and bond tensors evaluated for a particular geometry and conditioning. A change in charge feedback creates a new state. Several readouts can use the same state within one pass.

## Component map

The [coupled model](../kernel/11_energy/10_coupled_model.py#L3) extends `DualLayerFieldModel`. The names `ground` and `response` refer to parameter groups and readouts. In the current calculation the ground core produces the features that the response adapter reads. The following map follows the lifetime of a single evaluation.

| Operation | Definition | Information passed on |
| --- | --- | --- |
| Specify species, coordinates, cell and applied variables | [`Configuration`](../kernel/01_foundations/04_graphs.py#L79), [`ModelConfig`](../kernel/03_backbone/01_configuration.py#L4) | Structure, physical switches, dimensions and numerical conventions |
| Construct the graph and choose a periodic measure | [`AtomicData`](../kernel/01_foundations/04_graphs.py#L252), [`PeriodicGeometry`](../kernel/04_geometry/01_geometry.py) | Positions, shifted edges, graph indices and projectors |
| Propagate messages | [`FastEquivariantCoreO3`](../kernel/03_backbone/06_propagation.py#L56), [`FastEquivariantBlockO3`](../kernel/03_backbone/05_interaction.py#L3) | Parity-resolved tensors on atoms |
| Resolve bond features | [`EquivariantEdgeReadout`](../kernel/04_geometry/02_state.py), [`BackboneState`](../kernel/04_geometry/02_state.py#L4) | Aligned site, edge and image records |
| Read local energies | [`UniversalL1Potential`](../kernel/11_energy/01_potential.py#L186), `BackupGroundModel` | Atomic references, learned corrections and their graph sum |
| Read electric quantities | [`EquivariantAdapter`](../kernel/11_energy/01_potential.py#L378), [`BackupResponseModel`](../kernel/11_energy/01_potential.py#L436) | Site electronegativities, hardnesses, permanent dipoles and polarizabilities |
| Solve for charge and polarization | [`DifferentiableQEq`](../kernel/11_energy/03_electrostatics.py#L383), [`SelfConsistentPolarization`](../kernel/11_energy/04_polarization.py) | Constrained charges, induced dipoles, potentials and residuals |
| Evaluate dispersion and magnetism | [`D4DispersionLayer`](../kernel/11_energy/06_dispersion.py#L160), [`TimeReversalSpinHamiltonian`](../kernel/11_energy/07_magnetism.py#L19) | Dispersion energy, exchange, anisotropy and spin energy |
| Resolve the active calculation | [`SocketRegistry`](../kernel/04_geometry/03_registry.py#L216), [`_SocketPlan`](../kernel/04_geometry/03_registry.py#L174) | Order of energy, response and scattering operations |
| Differentiate the energy | [Geometry derivatives](../kernel/11_energy/02_derivatives.py#L661), [`CoupledForceConstants`](../kernel/09_hamiltonian/05_force_constants.py#L148) | Forces, stress, elastic curvature and vibrational response |

## Atomic representation

### Graph geometry

Each structure supplies atomic numbers, positions, three lattice rows and a periodicity flag per row. The graph stores a central index i in the first row of `edge_index` and a neighbor index j in the second. The translation $`\mathbf L_{ij}`$ identifies the image of j. The [propagation code](../kernel/03_backbone/06_propagation.py#L127-L135) forms

```math
\mathbf d_{ij}=\mathbf r_j+\mathbf L_{ij}-\mathbf r_i,
\qquad r_{ij}=\|\mathbf d_{ij}\|,
\qquad \mathbf u_{ij}=\mathbf d_{ij}/r_{ij}.
```

A single atom in a primitive cell can have many neighbors with its own index. Removing every edge with $`i=j`$ would remove these finite bonds. The [topology builder](../kernel/01_foundations/04_graphs.py#L582) retains translated images and excludes the zero-distance self-edge. It uses a double-precision distance test for isolated structures. Periodic structures use the Atomic Simulation Environment (ASE) or the optional MACE neighborhood implementation.

| Structure | Rank of periodic subspace | Mechanical deformation | Intensive normalization |
| --- | ---: | --- | --- |
| Molecule | 0 | Internal coordinates | Per molecule for a molecular response |
| Wire | 1 | Along the wire axis | Repeat length |
| Sheet | 2 | Within the lattice plane | In-plane area |
| Crystal | 3 | Full symmetric strain | Cell volume |

The periodicity flags also select the electrostatic image treatment. A large third lattice row assigned for file compatibility can leave the rank at two. The [strain projector](PHYSICS.md#mechanical-normalization) then excludes the vacuum direction, including for a sheet tilted away from the Cartesian axes.

### Radial filters and smooth neighborhoods

The default [radial basis](../kernel/03_backbone/03_radial_filters.py#L115) uses fixed Gaussians. Learned Gaussian centers and widths and a spherical Bessel basis are available as `trainable_gaussian` and `bessel`. The radial network maps these values to a separate coefficient for each contraction and channel.

For $`x=r/r_c`$ in the interval from zero to one, the [cutoff functions](../kernel/03_backbone/03_radial_filters.py#L3-L27) are

```math
\begin{aligned}
f_{\rm poly}(x)&=(1-x)^3(1+3x+6x^2),\\
f_{\rm cos}(x)&=\tfrac12[1+\cos(\pi x)].
\end{aligned}
```

Both vanish outside the cutoff. The default polynomial has zero first and second derivatives at the outer boundary. The cosine has zero slope but finite curvature there. A force-constant calculation resolves this difference when a bond enters the graph.

A hard neighbor count in the denominator would change the weight of every other edge when a neighbor disappears. The current [aggregation](../kernel/03_backbone/05_interaction.py#L205-L215) instead uses the same envelope to define the mass of the neighborhood. For messages $`m_{ij}`$ that already contain one cutoff factor,

```math
n_i=\sum_j f_c(r_{ij}/r_c),\qquad
\bar m_i=\frac{\sum_j m_{ij}}{\sqrt{1+n_i^2}} .
```

The denominator approaches unity for an isolated atom. At high coordination it approaches the sum of the cutoff weights. The earlier count-based average remains available through the checkpoint's physics revision.

### Element representation

The categorical encoder learns a scalar vector for each element in the table. The [continuous encoder](../kernel/03_backbone/02_tensor_bases.py#L198) maps a normalized set of elemental properties to the same space. Group and period describe shell filling, while electronegativity, first ionization energy and electron affinity characterize charge transfer. Atomic radius, mass and a group-based valence estimate complete the input.

The table order also selects the atomic energy references. A permutation of species requires the same permutation of the embedding and reference rows. The optional noise and mixing operations act on the continuous descriptors during training. Their default amplitudes and selection probability are zero.

### Tensor channels and inversion parity

With H hidden channels and N sites, the Cartesian basis stores each independent angular component once. The [basis construction](../kernel/03_backbone/02_tensor_bases.py#L7-L78) fixes the five traceless quadratic components. For rank three it symmetrizes cubic monomials, removes traces and orthonormalizes the remaining tensors. The default representation propagates through angular order two.

| Field | Shape | Representation | Example of a source |
| --- | --- | --- | --- |
| `s` | N × H | Even scalar, 0e | Element identity or the projection of a polar vector on a bond |
| `v` | N × H × 3 | Polar vector, 1o | Unit bond direction |
| `a` | N × H × 3 | Axial vector, 1e | Cross product of polar vectors |
| `t2` | N × H × 5 | Even rank two, 2e | Symmetric traceless bond dyad |
| `t3` | N × H × 7 | Odd rank three, 3o | Traceless cubic direction when `e3mu_use_l3=True` |

A common translation cancels in every relative vector. An orthogonal map R sends a polar vector to $`R\mathbf v`$ and an axial vector to $`\det(R)R\mathbf a`$. Together these laws give the default backbone its [E(3) equivariance](WHY_E3_MIU_GNN.md). Only the scalar features have nonzero initial values in the ordinary atomic pass.

For a particular channel, suppressing its index, three scalar paths in the [edge update](../kernel/03_backbone/05_interaction.py#L148-L193) are

```math
m^{(s)}_{ij}=
  w_0(r)s_j+w_1(r)\mathbf v_j\cdot\mathbf u_{ij}
  +w_2(r)T_j^{(2)}:(\mathbf u_{ij}\otimes\mathbf u_{ij}).
```

The optional rank-three contraction adds a cubic projection. The cross product of a polar vector with the bond direction enters the axial channel. Crossing an axial vector with the same direction gives a polar message. At a site the [update network](../kernel/03_backbone/05_interaction.py#L217) reads the existing scalar, the aggregated scalar and the squared norms of the incoming state. Scalar coefficients multiply all Cartesian components of each tensor together. Two learned linear mixtures of the polar channels also generate an axial vector through their cross product.

### A bend at fixed bond lengths

Place identical neighbors 3 Å from a central site and vary their angle from 90° to 180°. Their separation is at least $`3\sqrt{2}`$ Å. With a 4 Å cutoff, only the two central bonds and their reverse edges exist. Every radial weight stays constant. The first scalar messages carry no information about the bend.

For unit bond directions u and w, a first polar feature is proportional to $`u+w`$. The corresponding quadrupole is proportional to $`Q(u)+Q(w)`$, where $`Q(u)=uu^{\mathsf T}-I/3`$. The identity $`Q(u):Q(w)=\cos^2\theta-1/3`$ gives the two normalized squared norms

```math
\begin{aligned}
P_1(\theta)&=\|u+w\|^2/2=1+\cos\theta,\\
P_2(\theta)&=\tfrac38\|Q(u)+Q(w)\|_{\rm F}^2
            =\tfrac14+\tfrac34\cos^2\theta .
\end{aligned}
```

A straight pair cancels in the vector channel and reinforces in the quadrupole channel. These opposite limits are visible at the right edge of panel **b**. The scalar change appears one interaction later, after the update has access to the tensor norms.

![A fixed-length bend, two angular laws, changes of the scalar channels and separate measurements with one or both norm inputs held fixed.](assets/generated/angular-messages.png)

*Transfer of angular information to scalar features.* Panel a shows the two bonds in the graph. In panel b, markers give the values before the final rank-two gate after inversion of the smooth magnitude bound. The lines follow the angular laws. Panel c follows eight central scalar channels relative to the straight geometry. Panel d records the largest change over angles and channels when selected inputs retain their straight-geometry values. “Polar only” and “Rank two only” identify the norm allowed to vary. The logarithmic axis resolves the small residual when both are fixed.

In the [double-precision calculation](assets/scripts/measure_angular.py) the first scalar update gives the same features at all 181 angles. After the second update the largest change in a scalar channel reaches 1.851 × 10⁻⁵. Fixing the polar norm reduces the change to 3.041 × 10⁻⁸, and fixing both norms leaves 2.220 × 10⁻¹⁶. The relative amplitudes in the [angular curves](assets/generated/angular-messages.json) depend on the initialized weights, while the contraction laws depend only on geometry.

```bash
python3 docs/assets/scripts/measure_angular.py --out-dir build/angle
python3 -m pytest -q tests/test_euclidean_symmetry.py -k bond_angle
```

### Bond features and exchange of endpoints

After the final interaction, the [edge readout](../kernel/04_geometry/02_state.py#L139-L166) combines endpoint features, direction and radial functions. Reversing an edge exchanges i with j and changes the lattice image to its negative. Inversion of the whole specimen preserves the atom indices. The two operations answer different symmetry questions.

The scalar difference $`s_j-s_i`$ illustrates how a bond coefficient can be even under inversion and odd under endpoint exchange. The [reverse-edge map](../kernel/04_geometry/02_state.py#L168-L199) pairs integer lattice offsets, leaving Cartesian displacements differentiable in both positions and cell vectors. The option `enable_parity_split` provides channels of definite exchange symmetry on each bond. The independent option `e3mu_use_parity` separates polar and axial vectors under spatial inversion.

## Energy head

For the local potential, let z denote an element index and $`b_z`$ its fitted reference energy. With a single energy reference the [readout](../kernel/11_energy/01_potential.py#L263) takes the form

```math
U_{\rm short}=\sum_i\left[b_{z_i}+f_\theta(s_i+c_g)+p_i\right].
```

The graph correction $`c_g`$ projects the [intensive descriptor](../kernel/03_backbone/07_readout.py#L70) $`(Q_g/N_g,1)`$ when charge conditioning is enabled. Replication by a factor m changes both Q and N by m. It leaves this input unchanged. The optional term $`p_i`$ contracts [moments of neighbors](../kernel/11_energy/01_potential.py#L67-L101) from different radial channels when `pes_moment_cutoff` is positive.

The [reference fit](../kernel/01_foundations/04_graphs.py#L750) uses the composition matrix with one column per element. If every cell has the same stoichiometry, only one linear combination of the atomic references is identifiable. Regularization selects a finite solution. The [multi-source procedure](MULTISOURCE_AND_CALIBRATION.md) also estimates source-dependent offsets. At fixed composition the offsets shift the zero of energy and leave atomic forces unchanged.

## Response representation

The [response adapter](../kernel/11_energy/01_potential.py#L378) starts as the identity. Its scalar outputs supply charge proposals, electronegativities, hardnesses, a dispersion scale and coefficients for directional readouts. A polar vector contributes to a dipole through a scalar weight. A symmetric traceless tensor contributes the anisotropic part of the atomic polarizability. The [local tensor bound](PHYSICS.md#two-tensor-constructions) ties its magnitude to the positive isotropic part.

The charge proposal can be corrected to the specified total. With charge equilibration active, a constrained solve determines how the total distributes among the sites. The static molecular dipole can then include charge displacement, permanent site dipoles and induced dipoles. In a periodic calculation the [local charge-flow term](PHYSICS.md#born-effective-charge-and-clamped-ion-piezoelectricity) enters the displacement and strain responses.

Three matrices carry different physical information.

| Matrix | Basis and source | Observable |
| --- | --- | --- |
| Magnetic anisotropy | Cartesian spin components at a site, [magnetic layer](../kernel/11_energy/07_magnetism.py#L19) | Orientation-dependent energy and effective field |
| Aligned electronic Hamiltonian | Fixed orbital subspace per graph, [`WavefunctionHamiltonianHead`](../kernel/11_energy/07_magnetism.py#L136) | Diagonal shifts and orbital mixing in a reference eigenbasis |
| Band Hamiltonian and overlap | Site-centered orbitals on translated cells, [`BandHamiltonianSocket`](../kernel/09_hamiltonian/03_band_socket.py#L3) | Bloch states, transitions and displacement matrix elements |

The aligned head pools site scalars and predicts the independent triangular entries of a symmetric matrix. Its [wavefunction alignment objective](PHYSICS.md#wavefunction-alignment-and-electronic-hamiltonian) provides gradients to the representation during training. The band calculation retains the image of each bond until the phase factor for a given wave vector has been applied.

## Mixed-granularity feedback

An initial pass evaluates the local state, site charges and spin readouts. When feature-wise linear modulation (FiLM) is active, the [conditioning step](../kernel/11_energy/10_coupled_model.py#L794-L866) forms a vector of four scalar quantities per atom. Write $`b_L(x)=x/\sqrt{1+(x/L)^2}`$ for smooth saturation and $`n_i`$ for the cutoff mass defined earlier. In an active region of the current model,

```math
\begin{aligned}
p_i^{\rm spin}&=
  \frac{\sum_j f_c(r_{ij}/r_c)\,\mathbf S_i\cdot\mathbf S_j}
       {\sqrt{1+n_i^2}},\\
c_i&=\bigl(\tanh q_i,\tanh(\phi_i/10),
    b_4(\|\mathbf S_i\|^2), b_4(p_i^{\rm spin})\bigr).
\end{aligned}
```

Every entry is invariant under spatial transformations and simultaneous reversal of all spins. Reversing a single spin preserves its length but changes the pair contribution. The [four-site perturbation](PHYSICS.md#mixed-magnetic-mechanical-and-electric-response) measures the resulting redistribution of charge when the alignment weights are active.

For each interaction, an affine map of $`c_i`$ produces three H-component arrays $`g_s,b_s,g_T`$. A site activity mask multiplies the projected values, including the learned bias. The [modulation](../kernel/03_backbone/06_propagation.py#L183-L203) is

```math
\begin{aligned}
s'&=(1+0.25\tanh g_s)s+b_5(b_s),\\
T'&=(1+0.25\tanh g_T)T .
\end{aligned}
```

One tensor gain per channel multiplies the polar, axial and higher-rank features. A zero activity mask gives the identity. In a new joint spin and FiLM model the [spin-dependent columns](../kernel/11_energy/10_coupled_model.py#L24-L30) start at zero. Their weights learn how strongly local bonding responds to magnetic order.

With the default `film_zero_field=True`, the feedback passes compute charges at zero applied field and the final solve includes the requested field. The next pass receives the mean of the old and new charges. The same rule applies to the potential when periodic charge flow is active. The model records changes in charges and magnetic moments over a prescribed number of updates, two by default. The [coupling chapter](COUPLING.md) traces a perturbation through these passes.

## Execution by physical dependency

The [registry](../kernel/11_energy/01_potential.py) binds eleven physics modules, called sockets, to a common model. The [execution plan](../kernel/04_geometry/03_registry.py) orders the active calculations. It adds an induced-polarization step, `polarization_deq`, which shares the static response interface.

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
| Response | `exciton_bse` | Bound electron–hole excitations | [ExcitonBSESocket](../kernel/05_response/06_response_sockets.py) |
| Response | `nonlinear_shg` | Second-harmonic generation | [NonlinearSHGSocket](../kernel/05_response/06_response_sockets.py) |
| Scattering | `epc_socket` | Electron–phonon matrix elements and linewidths | [ElectronPhononSocket](../kernel/05_response/06_response_sockets.py) |

The [ordering rules](../kernel/04_geometry/03_registry.py#L128-L171) distinguish a required input from an order preference. Dispersion requires the charge solution. When induction also runs, it precedes dispersion. The screened optical calculation takes the static response as an input. It can use a learned electronic prior or a baseline derived from bands. The [selection method](../kernel/11_energy/10_coupled_model.py#L86) adds the band and static calculations when the user selects electron–phonon coupling.

The matrix below lists only direct dependencies. Reading upward from the last row leads to the electronic states and the dielectric response that screen the polar interaction. Indirect couplings enter through the shared state and derivatives of the assembled energy.

![Source lines in the kernel by topic, with a matrix distinguishing required dependencies and optional ordering.](assets/generated/kernel-architecture-scale.png)

*Source organization and calculation order.* **a**, Line counts for the seventeen sections of the [source index](../kernel/README.md). **b**, Each row consumes inputs from the marked columns. Teal denotes a required predecessor. Gold denotes ordering when both operations are active. The induction step brings the number of operations in this matrix to twelve. The [registry](../kernel/11_energy/01_potential.py#L3) exposes eleven selectable sockets.

### Availability, selection and supervision

The [state resolver](../kernel/04_geometry/03_registry.py#L278) compares selected operations with the periodic domains in the data manifest. An available module that matches the request receives `AUTO_ACTIVE`. An unselected or unmatched operation receives `OPTIONAL_COMPAT`, while `UNAVAILABLE` marks an implementation absent from the model. Each record carries the reason for the choice and the corresponding weight.

A training label has a separate mask. A calculation can require an intermediate quantity on a graph that has no label for it. For example, charge-dependent dispersion needs the charge solution even if the data contain only an energy. The loss acts on the energy. Its derivative reaches the charge model through the dispersion calculation. The [data chapter](DATASETS.md) gives the representation of missing targets.

### Configuration dependencies

| Objective | Configuration and required information |
| --- | --- |
| Spatial inversion and higher angular order | `e3mu_use_parity=True` selects the parity-resolved core. `e3mu_use_l3=True` adds rank three. [`FastEquivariantCore`](../kernel/03_backbone/06_propagation.py#L4) retains the earlier proper-rotation implementation for compatible weights. |
| Constrained electrostatics | `enable_qeq` or `enable_pme` constructs a charge solver. Geometry, the periodic response mode and the selected kernel fix its image sum. |
| Induction and dispersion | `enable_deq` constructs the induced-dipole solver. `enable_d4` selects dispersion with charge input. The molecular calculation uses the [D4 dependencies](PHYSICS.md#dft-d4-dispersion). |
| Magnetic order | `enable_spin` constructs the spin layer. `enable_dmi` includes the Dzyaloshinskii–Moriya term with the parity-aware core. Noncollinear information distinguishes antisymmetric exchange from isotropic exchange. |
| Feedback | `enable_film` requires the parity-aware core. Electric or magnetic activity supplies the conditioning. |
| Electronic matrices | `enable_waloss` selects the fixed-basis auxiliary head. An orbital basis and an image convention define the separate band model. Selecting it enables the directed-edge split. |
| Collective spectra | `linear_optics_rpa` supplies the common spectral calculation for `exciton_bse` and `nonlinear_shg`. Each spectrum uses its own requested frequency grid. |

The [training stages](../kernel/11_energy/10_coupled_model.py#L110-L135) determine which modules are eligible during optimization. Base covers potential, charge, dispersion, elastic and magnetic calculations. Response extends eligibility to fields, optics, bands and scattering, while Joint selects the full registry. At each step the [training schedule](TRAINING_AND_VALIDATION.md) determines which parameters change and which observations contribute gradients. The stage numbers in the matrix above describe dependencies within a physical calculation.

## A single energy for forces and effective fields

The [energy function](../kernel/04_geometry/03_registry.py#L196) sums six arguments,

```math
U=U_{\rm short}+U_{q,\rm site}+U_{q,\rm Coul}
  +U_{\rm disp}+U_{\rm spin}+U_{\rm resp}.
```

For an equilibrated charge distribution the external charge work is already present in the site term. The permanent-dipole calculation includes explicit charge work only on the path that needs it. Likewise, an induction solve contributes the stationary polarization energy once. Expanding the [field perturbation](PHYSICS.md#electric-perturbation-response) explains the factor of one half that accompanies a linear induced dipole.

### Energy and derivative order

| Variation of the state | Quantity obtained | Derivative used in fitting |
| --- | --- | --- |
| Displacement | Negative position gradient, the atomic force | Mixed derivative with respect to position and parameters |
| Symmetric strain | Energy gradient divided by the periodic measure | Strain–parameter derivative |
| Cartesian spin | Negative spin gradient, the effective field | Spin–parameter derivative |
| Homogeneous electric field | Negative field gradient, the dipole | Field–parameter derivative |
| Two displacements | Force constants | Parameter derivative of an energy Hessian |
| Displacement and electric field | Born effective charge, with the periodic charge-flow convention where selected | Derivative of the mixed response |
| Internal displacement and strain | Coupling for the [relaxed stiffness](PHYSICS.md#elastic-symmetry-and-internal-stability) | A projected linear solve for the internal displacement |

Fitting a force requires the gradient of the energy to remain differentiable in the model parameters. Fitting a force constant adds a second position derivative before that parameter derivative. When an experiment probes selected directions of motion, a Hessian–vector product evaluates the required projection directly.

### Output contract

The [forward result](../kernel/11_energy/10_coupled_model.py#L1275-L1334) groups observables by physical meaning. Component names preserve the conventions of earlier checkpoints.

| Population | Principal keys | Interpretation |
| --- | --- | --- |
| Graph energy | `energy`, `energy_short`, `energy_qeq`, `energy_pme`, `energy_d4`, `energy_spin`, `energy_response` | Total and its six terms. The field `energy_pme` holds the Coulomb contribution across boundary conditions. |
| Atoms and cells | `forces`, `stress`, `stress_sheet`, `stress_wire`, `stress_l1`, `stress_l2`, `stress_l3`, `stress_dispersion` | Derivatives and requested component stresses |
| Electric response | `charges`, `atomic_dipoles`, `induced_dipoles`, `dipole`, `atomic_polarizability`, `polarizability`, `bec`, `piezoelectric` | Site charges and moments, graph dipole, field and displacement derivatives |
| Dispersion and magnetic interaction | `c6`, `spin_pair_index`, `Jij`, `Di`, `DMIij` | Dispersion diagnostics, bond labels, site anisotropy and pair couplings |
| Magnetic response | `magnetic_moments`, `effective_field`, `magnetoelastic_stress` | Predicted moments, energy gradients and a same-geometry stress difference with `reference_spins` |
| Mechanics | `elastic_tensor`, `elastic_voigt`, `stiffness_sheet`, `binding_energy_areal` | Cartesian and reduced stiffnesses, areal binding readout |
| Electronic observables | `orbital_hamiltonian`, active band and optical outputs | [Matrix conventions](QUANTUM_BAND_AND_EPC.md) and [spectral grids](OPTICAL_RESPONSE.md) |

The activity fields and [solver diagnostics](PHYSICS.md#solver-diagnostics) disambiguate a computed zero from a schema entry filled with zeros. A zero magnetic moment in a calculation with no active spin branch carries no magnetic label.

## Electronic and vibrational states

A displacement affects an optical transition through the energies and wave functions of the two electronic states. It affects scattering through a matrix derivative contracted with a normal mode. The first operation sums over occupied and unoccupied bands. The second connects a state at k to one at k + q. The diagram shows where these operations reuse the same electronic representation.

![Real-space orbital matrices lead to bands and optical transitions. The lower path combines a lattice mode with electronic states.](assets/proposal/quantum-band-epc-supercell.png)

*Electronic and vibrational states.* The normalized honeycomb example follows the same path in reciprocal space for bands and phonons. The optical calculation samples the full zone. A polar displacement produces an additional electric field whose screening depends on the carriers. [Vector figure](assets/publication/pdf/Figures/quantum-band-epc-supercell.pdf)

A line through reciprocal space can show the locations of band extrema. Optical weight also depends on transition amplitudes away from that line. The [band and scattering chapter](QUANTUM_BAND_AND_EPC.md) follows the Bloch sums through the overlap metric and compares the resulting dispersion with an analytical chain.

The phonon calculation has two energy choices. The default `short_polar` route combines a short-range calculation with the selected polar terms. The `coupled_exact` route differentiates the active coupled energy in a commensurate cell. Recording the energy choice with a phonon spectrum fixes which restoring forces enter the comparison.

## Source organization and execution

The [single-file kernel](../E3_miu_GNN.py) remains the executable source. The [directory tree](SOURCE_MAP.md#kernel-directory-tree) exposes the same definitions in individually readable files. Reconstruct a calculation by following the relevant row of the component map to its readout, then the corresponding term of the energy or response calculation.

[PyTorch and MLX](MLX_BACKEND_AND_PARITY.md) read the same parameters and dependency order. The PyTorch graph computes reference derivatives. The Apple silicon path evaluates the selected operations in MLX and returns parameter derivatives through a vector–Jacobian product. Comparing a force alone tests the position gradient. Comparing the gradient of a force loss tests a further derivative through that calculation.

### Checkpoint boundary

A [native mixed model](../kernel/11_energy/10_coupled_model.py#L360) stores the configuration, ordered element numbers and atomic references alongside the complete parameter dictionary and its ground and response subsets. Metadata identify the active sockets, gap calibration and fingerprint of any bound electric position operator. Weights-only loading reads the dictionary format. The explicit compatibility option also accepts legacy files containing the model object.

The [model configuration](../kernel/03_backbone/01_configuration.py) distinguishes the physics revision from optical and module serialization versions. For example, the [band readout](../kernel/09_hamiltonian/03_band_socket.py#L106-L116) assigns versions 5, 6 and 7 to the legacy, multipole and coupled environments. The [optical kernel](../kernel/05_response/04_optical_kernel.py#L93-L103) records the selected independent-particle and screening construction. The [loader](../kernel/11_energy/09_checkpoints.py) checks the quantum state and maps compatible tensors.

When an earlier file supplies only a subset of parameters, construction initializes the remaining layers. For a paired calculation, load the checkpoint once and evaluate both structures with that instance. The [interface examples](API.md) fix the seed and record the model configuration. The [SevenNet-compatible TorchScript wrapper](../kernel/12_mlx/11_torchscript.py#L286) exports the short-range potential. Use its native ground-state counterpart for a force comparison on the same shifted edges.
