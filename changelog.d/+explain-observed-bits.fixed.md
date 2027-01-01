<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ExplainabilityEngine`: `verify` replays every decision from its own seed, threshold and length. It compared the last
bitstream of a neuron with the first decision under its name, so a neuron explained at two timesteps could be reported
as a mismatch. `explain_spike` takes the state of the generator (`seed`) and the bits that were seen (`observed`),
which the replay is then compared with; before, the engine compared its own replay with itself. `all_hashes_valid`
tells whether the nodes still follow from their bits, and `ProvenanceTrace.chain_hash` covers the descriptions and
metadata, so hashes differ from earlier versions.
