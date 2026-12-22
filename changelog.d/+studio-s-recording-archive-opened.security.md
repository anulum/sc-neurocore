<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's recording archive opened each verified member through a path after checking that it was not a link,
so a member replaced by a link between the check and the open would have been followed. Each member is now
opened without following a link or waiting on a FIFO, and the opened member must be an ordinary file, so a
replaced member stops the package with an error.
