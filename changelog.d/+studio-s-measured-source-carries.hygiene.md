<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's measured source no longer carries lint or type suppressions it can do without. The network graph
parser narrows a population's neuron type through a type guard instead of two `type: ignore` comments, and the
process worker and replay-pack identity check lose `noqa` comments for a rule the repository does not enable.
