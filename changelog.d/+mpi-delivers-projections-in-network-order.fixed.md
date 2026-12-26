<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`Network.run(backend="mpi")` failed with a `KeyError` when the target of a projection was not a population of the
network; the Python backend runs such a network, and the MPI backend does now. It also adds the currents of the
projections in the order of the network. Before, it took the projections inside a rank first, so a sum of three or
more could differ from the Python backend in the last bit, and at a threshold in a spike.
