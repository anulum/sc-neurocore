<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The bit-true C and Rust kernel of a neuron refuses a name that the neuron does not define, as the RTL compile does.
The generator wrote such a name into source that did not compile, and `POST /api/precision` and `POST /api/ir/cosim`
answered HTTP 500 for a reset that reads an unknown name; they answer HTTP 422 with the name now.
