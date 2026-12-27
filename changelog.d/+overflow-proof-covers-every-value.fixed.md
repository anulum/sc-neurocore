<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`prove_no_overflow` follows every value of the generated datapath and not the result alone. It called an expression
proven safe when only its last value fitted the word: at Q8.8, `a * b / c` with all three at 100 passed, although the
product 10,000 wraps in the circuit; so did a constant or a parameter outside the word, bounds given the wrong way
round and a bound that is not a number. The proof now covers names, constants, products, quotients, the sums between
them and the result, with the rounding of the circuit; bounds that describe no interval are refused; and
`limiting_term` of the result names the first term that can leave its width. An expression that passed before can fail
now. The guide states what the proof covers and that the update of a state needs a proof of its own.
