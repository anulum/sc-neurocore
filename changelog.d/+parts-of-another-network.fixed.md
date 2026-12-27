<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`Network.run` refuses parts that act on nothing. An input whose target was not in the network, and a projection to
such a population, were skipped without a word, and a projection from one never delivered a spike. Both now raise a
`ValueError` that names the population, as does a `PoissonInput` with more channels than its target has neurons. An
input without a target acts on the first population, as before.
