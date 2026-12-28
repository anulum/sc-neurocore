<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_forward` and `sc_forward_numpy` refuse weights that were not packed with a `TypeError`. They cut each weight down to
an integer and took its bits for a bitstream, so that weights between 0 and 1 gave an output of zero.
