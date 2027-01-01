<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
Eight settings of the UVM generator had no effect. `lfsr_seed_range`, `max_consecutive_ones`, `max_consecutive_zeros`,
`tolerance_bits` and `check_probability` now act in the generated files, and `cross_coverage` crosses every input word
with every output. A `golden_model_type` other than `"bit_true"`, a non-empty `formal_property_map` and limits that no
word can meet raise a `ValueError`. Random words with a lower limit on their density no longer fall below it.
