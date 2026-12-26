<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A NIR file keeps its timestep on every way through Studio. The export states the timestep and the reset rule in the
execution settings of the NIR bridge, and `from_nir` also takes the timestep of files that Studio exported before.
`POST /api/nir/compile` compiles for the timestep of the file instead of one time unit, returns it as `dt`, and accepts
files with another timestep than one. The import into the network canvas takes the timestep that a file states, counts
the propagation step of the runtime in it, and refuses reset by subtraction, which it used to read as an ordinary
reset. `sc-neurocore scnir export` and `sc-neurocore deploy` use the timestep of the file when none is given, and so do
`export_scnir_from_nir` and `compile_nir_graph` with `dt=None`. `deploy` answers a file that it cannot read with one
sentence.
