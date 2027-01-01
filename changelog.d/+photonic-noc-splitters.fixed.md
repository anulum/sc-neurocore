<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The optical power budget of `photonic_noc` counts the light that a source loses by dividing it among its targets: a
node with `k` targets has `ceil(log2(k))` stages of splitters with 3.31 dB each. It lists every signal with its own
gate, so weights in both directions between two nodes are two paths, and no signal is charged for gates that other
targets use. `SCToPhotonic.compile` no longer inverts the input of a node that has only one.
