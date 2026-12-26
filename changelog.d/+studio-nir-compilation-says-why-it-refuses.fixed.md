<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`POST /api/nir/compile` says why a graph cannot become a circuit. A value that is no number, a file without neurons, a
time constant that the word cannot hold or a damaged file answered HTTP 500 with `Studio job failed.`; they answer
HTTP 422 with the reason and the name of the node now. Two nodes or connections that would share one stream of the
SC-NIR document are both named, and a module name that ends in a line break is refused.
