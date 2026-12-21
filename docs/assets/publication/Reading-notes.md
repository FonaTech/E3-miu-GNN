# Reading notes

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

## Shared features and staged physical observables

[Diagram](pdf/Figures/socket-v6-unified-backbone.pdf) · [Figure caption](Captions.md#shared-features-and-staged-physical-observables)

Spatial inversion reverses the polar vector at the gold site and preserves the axial vector below it. Each factor in the cross product changes sign. The [angular sweep](../../ARCHITECTURE.md#a-bend-at-fixed-bond-lengths) holds two bond lengths fixed and follows the polar and rank-two features through the next interaction.

The filled point on the energy curve lies to the right of the minimum. A positive slope gives a negative radial force, directed toward shorter separation. In the scattering plot, the arrow connects two valleys in the electronic dispersion. A phonon carries the difference in crystal momentum up to a reciprocal lattice vector.

## Screening, bound excitons and second-harmonic generation

[Diagram](pdf/Figures/optical-dyson-bse-shg-pipeline.pdf) · [Figure caption](Captions.md#screening-bound-excitons-and-second-harmonic-generation)

The bare and screened spectra share a photon energy axis. In the [two-pole calculation](../../OPTICAL_RESPONSE.md#screening-a-pair-of-transitions) the local field shifts weight toward the higher resonance. At the intermediate screening strength the two peaks exchange their order in height.

An excited electron can bind to the hole left in the valence band. A bound state gives a discrete absorption peak below the continuum when its optical matrix element is finite. The [electron–hole calculation](../../OPTICAL_RESPONSE.md#bound-electronhole-pairs) distinguishes these bright states from states that carry no optical weight.

The coral arrows show local second-order dipoles. Their vector sum survives in the structure on the left. On the right, inversion partners have opposite dipoles. The [two coordination environments](../../OPTICAL_RESPONSE.md#second-harmonic-generation) test this cancellation at every incident energy.

## Bloch states, lattice vibrations and polar scattering

[Diagram](pdf/Figures/quantum-band-epc-supercell.pdf) · [Figure caption](Captions.md#bloch-states-lattice-vibrations-and-polar-scattering)

Matching colors identify wave vectors on the path through the first Brillouin zone and the band plot. The gold arrow marks a vertical transition at fixed wave vector. The optical sum includes transitions throughout the zone. The [chain calculation](../../REPRODUCIBILITY.md#electronic-and-acoustic-dispersion-in-a-chain) shows the different effects of overlap and lattice translation on the two dispersions.

The sublattices move in opposite directions in the zone-center optical mode. A rigid translation gives a zero-frequency acoustic mode. The lower right diagram shows a polar vibration producing an electric field that mobile carriers can screen. The [scattering amplitude](../../QUANTUM_BAND_AND_EPC.md#the-macroscopic-electric-field) sums the screened polar interaction and the short-range deformation potential before taking the squared magnitude.

## Reference alignment and training-set calibration

[Diagram](pdf/Figures/multisource-0d-3d-contract.pdf) · [Figure caption](Captions.md#reference-alignment-and-training-set-calibration)

At fixed composition the elemental correction has the same value for all configurations. Translating the energy curve vertically preserves its slope and the atomic forces. The [composition experiment](../../MULTISOURCE_AND_CALIBRATION.md#a-controlled-test-with-an-unseen-element) isolates the portion of this shift that transfers to an element absent from a source.

The switches reproduce the target mask of the bulk crystal. A closed switch passes an observation to the loss even if its value is zero. The upper plot marks the threshold of maximum balanced accuracy in a synthetic training population. The [score distributions](../../MULTISOURCE_AND_CALIBRATION.md#worked-calibration-experiment) change in the held-out sample below, while the vertical threshold stays fixed.

## Observables and gradients across backends

[Diagram](pdf/Figures/mlx-metal-dual-backend.pdf) · [Figure caption](Captions.md#observables-and-gradients-across-backends)

The lower curve gives the force from the negative slope of the energy curve above it. A force loss requires mixed energy derivatives in positions and model weights. The [copper calculation](../../MLX_BACKEND_AND_PARITY.md#independent-perturbation-of-one-weight) varies one weight and measures the resulting change in the force loss independently.

The gold point marks the loss derivative at the output. Apple MLX computes a vector–Jacobian product for each active calculation and returns the summed parameter gradients to PyTorch. Circles mark observables and squares mark parameter gradients. The [comparison](../../MLX_BACKEND_AND_PARITY.md#geometries-and-objectives) uses identical physical inputs on both paths.

## A common energy for atomic, electric and magnetic interactions

[Diagram](pdf/Figures/mixed-granularity-charge-spin-film.pdf) · [Figure caption](Captions.md#a-common-energy-for-atomic-electric-and-magnetic-interactions)

Charge equilibration redistributes charge among the atoms at fixed total charge. For the neutral pair shown here, electric field lines cross each equipotential at right angles. The [neutral-pair solution](../../COUPLING.md#a-neutral-pair-in-a-uniform-field) shows how the charge transfer depends on the potential difference and the hardness in the neutral direction.

For this ferromagnetic pair the teal field at each site points along the coral spin on the neighboring site. Reversing both spins reverses both fields and preserves the dot product that sets the exchange energy. Reversing only one spin changes the sign of the pair alignment.

Charge, potential, squared spin length and alignment enter the atomic update. The model learns a gain and a shift for scalar features and one gain per directional channel. After the specified updates, the model differentiates the sum of active energy contributions. The [four-site calculation](../../REPRODUCIBILITY.md#full-matrices-and-perturbation-size) shows how the alignment input changes both forces and electric response.
