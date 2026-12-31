<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An image gets another tag from the Docker workflow only when that workflow has
signed it and a new scan finds nothing that has a repair. The tag then names the
digest of the image itself. Before, it named a new index around the image, under
which the signature and the bill of materials were not found.
