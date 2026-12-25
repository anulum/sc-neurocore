<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.nas.equiv.check_equivalence` with `run=True` and a `depth` of 1, 2, 3 or 4 answered `"PROVED"` and
`passed=True` for any two neurons, also for different ones: the check ended while the circuits were still held in
reset. Such a depth raises `ValueError` now; the least is 5. A proof made with a depth below 5 shows nothing:
repeat it with a larger one. The default depth of 30 was not affected, and no other public function calls it.
