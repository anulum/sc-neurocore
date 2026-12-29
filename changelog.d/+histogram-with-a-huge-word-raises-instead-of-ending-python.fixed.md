<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`StochasticDoctor.compute_histogram` raises `MemoryError` or `ValueError` for a `word_size` whose bins do not fit in
memory. With the native core, the failed allocation used to end the whole Python process.
