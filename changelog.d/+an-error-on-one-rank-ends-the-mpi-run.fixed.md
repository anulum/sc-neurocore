<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
An error in a neuron, a projection or a monitor on one rank of `Network.run(backend="mpi")` left the other ranks
waiting for that rank without end, when the program did not exit after it. Now all ranks leave the run at the next
exchange: the failing rank raises its error and the others a `RuntimeError` that names the rank. That holds before the
first step, for a network that only one rank refuses because of a `StateMonitor` for example, and for the exchange of
the states and the delays after the last step too. Spikes that a `Population` subclass gives in a wider integer type
arrive as they are; fractions are refused with a `ValueError`.
