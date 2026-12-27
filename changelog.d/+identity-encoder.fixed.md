<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`TraceEncoder` tells words apart by all their letters and reads every alphabet. With the default of 64 bins it looked
at the first character only, so "method" and "model" gave the same spikes, and a Cyrillic text gave none. The rate of
a neuron no longer falls with the size of the network: a text drove 500 neurons with 16 spikes. More sentences than
steps are refused; the last ones were left out. `IdentitySubstrate.inject_experience` takes `duration_ms`.
