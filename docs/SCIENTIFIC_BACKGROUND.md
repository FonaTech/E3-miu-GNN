# Local bonding, collective charge and spin order

**E3-miu-GNN, by Yufeng Zhan and Guohua Hu.**

A change in boundary conditions can alter the force on an atom whose nearest neighbours remain in place. An applied voltage redistributes charge, and a magnetic rearrangement changes the exchange energy. E3-miu-GNN combines local information about chemical bonds with variables that describe the state of the surrounding material.

## Charge redistribution across a finite neighbourhood

Consider two sites separated by more than the distance covered by a fixed number of message-passing steps. Changing the electronegativity of one site changes the optimum distribution of a fixed total charge. The constraint couples the two sites even when no message can travel between them during those steps.

A [charge-equilibration calculation](PHYSICS.md) assigns an energy cost to changing the charge on each site. Coulomb interactions couple the site charges. The minimum of the combined energy fixes their distribution, and the local electric potential enters the next update of the atomic graph. This gives a distant change a direct route to a local force.

## Spin orientation and lattice motion

For a pair with exchange energy $`-J(r)\mathbf S_i\cdot\mathbf S_j`$, the radial force contains $`J'(r)\mathbf S_i\cdot\mathbf S_j`$. The effective field at the first site contains $`J(r)\mathbf S_j`$. The same derivative of the exchange integral controls the change in force with spin alignment and the change in field with distance.

The coupled model extends this pair example to many neighbours. Spin alignment changes atomic features through [scalar modulation](COUPLING.md). The total energy can then depend on spin orientation through the local bonding term as well as the explicit spin Hamiltonian.

## Dimensionality and the meaning of a measured response

A periodic calculation of a free-standing sheet often includes vacuum above and below the material. Doubling that vacuum doubles the cell volume while leaving the in-plane area fixed. Dividing a fixed in-plane energy derivative by the volume would halve the reported stress. A sheet stress normalized by area retains its value.

The [periodic geometry](../kernel/04_geometry/01_geometry.py) identifies the physical directions of periodicity. A wire uses its repeat length, a sheet its area and a bulk crystal its volume. At every periodic rank the positions and spins still transform in three-dimensional space. This distinction underlies the [E3 in the model name](WHY_E3_MIU_GNN.md).

## From energy derivatives to spectra

The curvature of the energy under atomic displacement determines the harmonic force constants. Atomic masses convert these constants into a dynamical matrix. Its eigenvectors specify the displacements that an electron experiences in each normal mode. The [electron–phonon calculation](QUANTUM_BAND_AND_EPC.md) contracts orbital derivatives with these mode patterns.

An optical spectrum also depends on the energies and strengths of electronic transitions. The [optical calculation](OPTICAL_RESPONSE.md) uses continuum poles, local-field screening and electron–hole interactions to describe this frequency dependence. Its low-frequency electronic response can be compared with the static response at fixed ionic positions.

The [research article](PAPER.md) relates these calculations to earlier work. The [numerical experiments](../IMPLEMENTATION_STATUS.md) examine the consequences of translation, inversion, spin reversal and cell replication.
