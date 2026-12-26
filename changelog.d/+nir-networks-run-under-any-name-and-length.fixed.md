<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A network read from a NIR file runs and exports whatever its nodes are called and however long it is. A node whose
name began with `_delay_` lost its incoming edges in `to_nir()`, so the written file could not be read again; a name
that met the one of an added feedback delay stopped the run; and a chain of about a thousand nodes ended in a
recursion error. A population now names itself when it gets another number of input values than it has neurons, where
surplus values were dropped without a word, and `step()` and `run()` refuse a name that is no input of the network,
where a misspelt one ran the network on zeros. Two threads may use a new network at the same time, where its feedback
loops could be opened twice and the network stayed wrong, and a network leaves the nodes and edges it was made from as
they are.
