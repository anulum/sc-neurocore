<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`tools/build_accel_backends.py` did not find the Go libraries of the Chialvo, Ibarz-Tanaka, Medvedev and Cazelles maps
nor the Mojo libraries of the Ibarz-Tanaka and Cazelles maps, because their names are shorter than those of their
sources. It pairs such a library with the source that has the name of the module that opens it. The tests of these
lanes were skipped on the hosted machines without a word, and the compiled lanes of three models fail there now when
their library is absent.
