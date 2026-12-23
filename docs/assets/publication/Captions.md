# Figure captions

## Shared features and staged physical observables

A shared backbone encodes the local environment of each atom in molecules, chains, sheets and bulk crystals. The four planes show scalar, polar vector, axial vector and second-rank tensor channels at the same sites. During the energy calculation, charge and spin information can modify the shared features through a bounded update. The response stage provides the band states and the static dielectric response needed for polar electron–phonon coupling.

[Print figure](pdf/Figures/socket-v6-unified-backbone.pdf) · [Mechanism and calculation](Reading-notes.md#shared-features-and-staged-physical-observables)

## Screening, bound excitons and second-harmonic generation

The independent-particle approximation (IPA) gives the bare spectrum. When the random phase approximation (RPA) includes local-field screening, the main absorption peak shifts to higher energy in this simulated example. The static response combines the zero-frequency electronic polarizability with a separate ionic contribution. Electron–hole attraction creates bound states below the continuum. The exciton model assigns optical weight to an effective bound resonance and the continuum of unbound pairs. In the lower right structure, inversion symmetry cancels the bulk electric-dipole contribution to second-harmonic generation. An optional sum rule uses the electron count to bound the continuum oscillator strength.

[Print figure](pdf/Figures/optical-dyson-bse-shg-pipeline.pdf) · [Mechanism and calculation](Reading-notes.md#screening-bound-excitons-and-second-harmonic-generation)

## Bloch states, lattice vibrations and polar scattering

The same Bloch states enter the optical calculation and the electron–phonon scattering vertex. The normalized honeycomb model uses the same reciprocal-space path for the electronic bands and phonon frequencies. The optical baseline includes transitions from the full zone. The force constants that determine the phonon frequencies are second derivatives of the supercell energy in the atomic displacements. The lower right diagram shows how mobile carriers screen the polar contribution to electron–phonon coupling.

[Print figure](pdf/Figures/quantum-band-epc-supercell.pdf) · [Mechanism and calculation](Reading-notes.md#bloch-states-lattice-vibrations-and-polar-scattering)

## Reference alignment and training-set calibration

At fixed composition, an additive correction aligns the reference energies of different sources while preserving the atomic forces. Replicating a cell and its total charge by the same factor preserves the charge per atom. When both classes are present, the sampler balances the examples drawn from metallic and gapped systems. Only observed targets contribute to the loss. In the synthetic example, the classification threshold fitted on training scores stays fixed throughout evaluation on the held-out set.

[Print figure](pdf/Figures/multisource-0d-3d-contract.pdf) · [Mechanism and calculation](Reading-notes.md#reference-alignment-and-training-set-calibration)

## Observables and gradients across backends

The PyTorch reference implementation and the MLX backend on Apple silicon share one checkpoint and execution plan. Solid arrows carry the forward results from each backend, and dashed paths return the parameter gradients to the optimizer. During the PyTorch backward pass, the bridge computes a vector–Jacobian product (VJP) in MLX for each active job. The paired symbols represent separate comparisons of forward observables and parameter gradients in the archived test cases.

[Print figure](pdf/Figures/mlx-metal-dual-backend.pdf) · [Mechanism and calculation](Reading-notes.md#observables-and-gradients-across-backends)

## A common energy for atomic, electric and magnetic interactions

The model constructs a neighbor graph from molecular and periodic structures, including inputs from density functional theory (DFT). The E(3)-equivariant graph uses relative positions and separates polar from axial vectors. Spatial inversion reverses the polar vectors and preserves the axial vectors. The layer numbers distinguish physical contributions within the energy calculation. Charge equilibration (QEq) fixes the net charge of each structure and supplies atomic charges for the D4 dispersion correction. Periodic boundary conditions determine which lattice images enter the Ewald sum. The solver uses the resulting interaction matrix to determine the stationary charges. Exchange, single-ion anisotropy and the optional Dzyaloshinskii–Moriya interaction (DMI) couple the spins to the lattice. The negative gradients of the total energy in position and spin coordinates give the atomic forces and effective fields, respectively. Each entry in the force-constant matrix is a second derivative of the energy in atomic coordinates. Feature-wise linear modulation (FiLM) returns charge, potential and time-even spin information to the atomic features for a fixed number of updates.

[Print figure](pdf/Figures/mixed-granularity-charge-spin-film.pdf) · [Mechanism and calculation](Reading-notes.md#a-common-energy-for-atomic-electric-and-magnetic-interactions)
