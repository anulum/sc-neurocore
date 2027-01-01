<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`BoundarySyncProtocol.exchange` passes bitstreams between the partitions of a network. `decorrelation_buffer_bits` and
`sync_interval_timesteps` of `BoundarySyncConfig`, which had no effect, set the length of the buffer and the time
between two exchanges.
