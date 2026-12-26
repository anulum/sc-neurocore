<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
After `Network.run(backend="mpi")` on several ranks each rank held the new state of its own populations only. The
others stood where they were before the run, so `population.voltages` was wrong on every rank for a part of the
network, and a network that went on with `backend="python"` gave another result than one longer run. The ranks now
share the state of every population and the currents that are still in a delay. A model whose neurons hold something
that cannot leave a process, a lock or an open file for example, is refused on several ranks before the first step.
