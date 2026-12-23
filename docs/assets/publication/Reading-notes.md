# Reading notes

## Shared features and staged physical observables

[Diagram](pdf/Figures/socket-v6-unified-backbone.pdf) · [Figure caption](Captions.md#shared-features-and-staged-physical-observables)

Two opposite bonds contribute equal and opposite polar vectors. Their rank-two contributions add along the common axis, as the [angular sweep](../../ARCHITECTURE.md#a-bend-at-fixed-bond-lengths) illustrates at fixed bond length. Inverting both bond directions reverses each polar vector and preserves their cross product, which belongs to the axial channel.

In the energy curve the marked pair lies beyond the minimum. Its positive slope produces a radial force toward smaller separations. In the scattering diagram a phonon supplies the difference in crystal momentum between two electronic valleys, up to a reciprocal lattice vector.

## Screening, bound excitons and second-harmonic generation

[Diagram](pdf/Figures/optical-dyson-bse-shg-pipeline.pdf) · [Figure caption](Captions.md#screening-bound-excitons-and-second-harmonic-generation)

In the [two-pole calculation](../../OPTICAL_RESPONSE.md#screening-a-pair-of-transitions) the local field transfers weight toward the higher resonance. Comparing the bare and screened spectra on the same energy axis reveals the point at which the higher peak overtakes the lower one.

An excited electron bound to a hole can have an energy below the continuum edge. Its [transition dipole](../../OPTICAL_RESPONSE.md#bound-electronhole-pairs) determines whether this state produces an absorption line. A dark bound state has no weight in the electric-dipole spectrum.

The squared pump field has the same value at inversion-related sites, while their second-order dipoles point in opposite directions. Comparing the [two coordination environments](../../OPTICAL_RESPONSE.md#second-harmonic-generation) isolates the cancellation at each incident energy. A polar distortion can lift the cancellation.

## Bloch states, lattice vibrations and polar scattering

[Diagram](pdf/Figures/quantum-band-epc-supercell.pdf) · [Figure caption](Captions.md#bloch-states-lattice-vibrations-and-polar-scattering)

Absorption at negligible photon momentum connects occupied and empty states at the same wave vector. A band path samples a few directions, but the spectrum integrates transitions over the Brillouin zone. In the [chain example](../../REPRODUCIBILITY.md#electronic-and-acoustic-dispersion-in-a-chain), lattice translation supplies the phase of each hopping term and orbital overlap changes the dispersion through the metric.

At the zone center the acoustic mode translates the entire cell, while the optical mode moves the sublattices against one another. A polar vibration generates an electric field that mobile carriers can screen. The screened field and the local deformation contribute to a single [scattering amplitude](../../QUANTUM_BAND_AND_EPC.md#the-macroscopic-electric-field). Squaring their sum retains interference between the two contributions.

## Reference alignment and training-set calibration

[Diagram](pdf/Figures/multisource-0d-3d-contract.pdf) · [Figure caption](Captions.md#reference-alignment-and-training-set-calibration)

An elemental reference correction translates the energy curve by a constant at fixed composition, leaving its slope and the atomic forces unchanged. Holding one element out of a [source collection](../../MULTISOURCE_AND_CALIBRATION.md#a-controlled-test-with-an-unseen-element) isolates the part of this shift that transfers across sources.

A closed switch sends an observed target to the loss even when its measured value vanishes. For classification, the maximum of balanced accuracy in the training population determines the threshold. Its position remains fixed when the [held-out score distributions](../../MULTISOURCE_AND_CALIBRATION.md#worked-calibration-experiment) change.

## Observables and gradients across backends

[Diagram](pdf/Figures/mlx-metal-dual-backend.pdf) · [Figure caption](Captions.md#observables-and-gradients-across-backends)

The radial force is the negative slope of the energy as the atoms move apart. Fitting that force requires the sensitivity of the slope to each model weight. Perturbing one weight in [copper](../../MLX_BACKEND_AND_PARITY.md#independent-perturbation-of-one-weight) gives an independent estimate of the resulting change in the loss.

With [identical inputs on both paths](../../MLX_BACKEND_AND_PARITY.md#geometries-and-objectives), the derivative of the loss assigns a weight to each observable. Apple MLX contracts those weights with the observable derivatives and returns the summed parameter gradients to PyTorch.

## A common energy for atomic, electric and magnetic interactions

[Diagram](pdf/Figures/mixed-granularity-charge-spin-film.pdf) · [Figure caption](Captions.md#a-common-energy-for-atomic-electric-and-magnetic-interactions)

A potential difference drives charge between the two sites without changing their total charge. In the [neutral pair](../../COUPLING.md#a-neutral-pair-in-a-uniform-field) the hardness along that transfer direction sets the amount of charge displaced. Electric field lines cross the equipotentials at right angles.

Ferromagnetic exchange between two isotropic spins directs each local field along the neighboring moment. Reversing both spins reverses both fields and preserves the dot product in the energy. Reversing one spin changes the sign of that dot product.

Changing the alignment in the [four-site system](../../PHYSICS.md#mixed-magnetic-mechanical-and-electric-response) modifies both forces and electric response. Alignment, squared spin length, charge and potential determine a gain and shift for scalar features and a common gain for each directional channel. After the final update, differentiation acts on the sum of the active energy contributions.
