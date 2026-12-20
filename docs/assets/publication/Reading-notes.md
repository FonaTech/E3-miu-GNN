# Reading notes

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

## Shared features and staged physical observables

Spatial inversion reverses the polar vector at the gold site in the upper plane. The axial vector below keeps its direction because both factors in the cross product change sign. The filled point lies to the right of the energy minimum at the open circle. The radial force is the negative slope of the energy curve, so a positive slope indicates attraction. The arrow connects the initial and final Bloch states in two different valleys of the electronic band structure. A phonon carries the difference in crystal momentum up to a reciprocal lattice vector. The gold loop feeds charge and spin information back to the shared features. The analytic potential illustrates a single pair.

## Screening, bound excitons and second-harmonic generation

The bare and screened spectra share the same axes, with the independent-particle reference in pale blue. In this example, local-field screening shifts the dominant peak to higher photon energy and reduces its height. An excited electron can bind to the hole it leaves in the valence band of a crystal. The Bethe–Salpeter equation describes how this attraction produces discrete absorption peaks below the continuum edge. The coral arrows mark local second-order dipoles that reinforce each other in the structure on the left. On the right, inversion partners produce opposite dipoles that cancel the bulk electric-dipole contribution to the second harmonic. The screening curves come from the project simulation. The electron–hole pair and the local dipoles are schematic.

## Bloch states, lattice vibrations and polar scattering

Matching colours identify corresponding wavevectors on the path through the first Brillouin zone and the band plot. The gold arrow marks a transition at fixed wavevector, while the optical sum includes transitions throughout the zone. Energy curvature under atomic displacements determines the force constants. The sublattices move in opposite directions in this zone-centre optical mode. Rigid translation gives a zero-frequency acoustic mode. A polar vibration produces a long-range electric field that mobile carriers, shown in gold, can screen. The short-range deformation potential contributes separately to electron–phonon coupling. The band and phonon curves use a normalized honeycomb model. The polar interaction is a separate physical example.

## Reference alignment and training-set calibration

At fixed composition, the reference correction has the same value for all configurations of the atoms. Shifting the energy curve vertically preserves its slope and the atomic forces. The switches reproduce the target mask for the bulk crystal. An observed target enters the loss through a closed switch even if its value is zero. Missing targets stop at open switches. The upper plot marks the threshold that maximizes balanced accuracy among the candidates on the training set. The score distributions change in the held-out set below, but the threshold stays fixed. The score distributions come from a synthetic calibration example. The masks illustrate target availability in each archive.

## Observables and gradients across backends

On both backends, the lower curve gives the force from the negative slope of the energy curve above it. The force loss requires mixed derivatives of energy in positions and model weights. The gold point marks the gradient of the loss at the output of the forward calculation. MLX computes a vector–Jacobian product for each active job and returns the summed parameter gradients to PyTorch. Circles mark observables and squares mark parameter gradients. For each archived test case, the comparison uses matched inputs on both backends and checks each error against its own tolerance. The archived tests cover potential energy, joint charge and spin, charge-conditioned energy and optical response.

## A common energy for atomic, electric and magnetic interactions

Charge equilibration redistributes charge among the atoms while preserving the total charge specified for their structure. For the neutral pair shown here, electric field lines cross each equipotential at right angles. For this ferromagnetic exchange pair, the teal field at each site points along the coral spin on the neighbouring site. Reversing both spins reverses both fields. The exchange energy depends on their unchanged dot product. Charge, potential, squared spin length and pair alignment are unchanged by spin reversal. Each block learns a gain and shift for scalar features and a common gain for the directional features of each channel. After a fixed number of updates, the model sums the active energy contributions before calculating forces and fields.
