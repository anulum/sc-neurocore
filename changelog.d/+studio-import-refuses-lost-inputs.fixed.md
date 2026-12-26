<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The import of a NIR file into the network canvas refuses a file in which an outside input joins a projection at its
weight or its delay, and names every source of that node. It used to read the projection without that input and gave no
sign of it. A population that an input feeds directly is still read, and a note now says that it needs a drive.
