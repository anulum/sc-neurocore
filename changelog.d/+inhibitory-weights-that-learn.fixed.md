<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Inhibitory connections stay inhibitory when their weights change. A projection with a negative weight and
`plasticity="stdp"` lost it in the first step: every weight below zero was set to zero. `Network(fim_lambda=...)` did
the same to every projection with negative weights. Both now change the size of a weight and keep its sign. Positive
weights change exactly as before. The FAQ no longer recommends a range for `fim_lambda`; it came from phase
oscillators, and our own experiment with leaky neurons had refuted it.
