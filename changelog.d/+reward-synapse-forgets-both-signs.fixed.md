<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The reward-modulated synapse `hdl/sc_rstdp_synapse.v` learned something other than its rule. A depression was never
forgotten: one post spike before one pre spike left an eligibility of -4 for ever, and a reward 100,000 clocks later
took the weight from 1.0 to 0. A potentiation was gone after three clocks whatever `ELIG_DECAY` said, 128 pre spikes
in a row turned the trace negative, simultaneous spikes lost the depression, and a strong reward could wrap and clear
the weight instead of raising it to `W_MAX`.

Both signs decay to zero now with the time constant of `ELIG_DECAY`, every sum stops at its limit, simultaneous spikes
count for both sides, and a spike pair writes its amplitude times the trace of the other side. The register of the
eligibility has twice the fraction bits; the port `eligibility` keeps its width and shows the rounded value. A circuit
that uses the module therefore learns differently: with the default parameters and 40 post spikes after one pre spike
the eligibility reaches 18 units of Q8.8 instead of 57.
The HDL holds 634 formal statements with it (428 assert, 135 assume, 71 cover) in 94 proof jobs.
