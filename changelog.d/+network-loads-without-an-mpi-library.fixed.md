<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`import sc_neurocore.network` failed with `RuntimeError: cannot load MPI library` where `mpi4py` is installed and
the host has no MPI library for it, and so did `sc_neurocore.accel.mpi_driver`. Both load now. The MPI backend says
which of the two is missing, and `MPIDriver` works on one rank as it does without `mpi4py`. An `mpi4py` that is
installed and does not load is no longer reported as missing either.
