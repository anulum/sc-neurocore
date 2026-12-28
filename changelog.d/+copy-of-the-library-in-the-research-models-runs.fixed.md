<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`VonNeumannProbe.replicate` in `research/` copies the library that is imported, and the start script of the copy runs.
Until now it looked for the library in a folder that does not exist, after it had deleted a package of the same name in
the destination. A destination that holds such a package is refused now.
