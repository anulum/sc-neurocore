<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The functions of the core-engine bridge for lists of packed words (`sc_popcount_packed`, `sc_scc_packed` and
`sc_cordiv_packed`) take a NumPy array of the same words. Before, an array of more than one word ended with an error
about its truth value, and an array whose only word was zero with an `IndexError` or an error about unequal lengths.
The last two refuse words that are no integers with a `TypeError`, as the first one did; they had cut them down.
