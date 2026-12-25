<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A bounded equivalence proof that compares nothing is refused. `prove_equivalence` with a `depth` below
`reset_cycles + 2` and `build_equivalence_miter` with more than 255 `reset_cycles` ended before the first
comparison and reported any two modules as proven equal (`proven=True`). A proof made with such values shows
nothing: repeat it with a sufficient depth. The default values, the proof of the neuron in `hdl/equiv/` and
`compile-ir --equivalence-depth` were not affected.
