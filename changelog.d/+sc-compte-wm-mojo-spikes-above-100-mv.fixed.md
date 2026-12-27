<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Mojo runtime of the working-memory network takes a stimulus that lifts a cell above 100 mV within one timestep, for
example 5 microamperes for 0.02 ms. It refused the step with status 4, while Python counted the spike and reset the
cell. Both now give the same spikes and the same state.
