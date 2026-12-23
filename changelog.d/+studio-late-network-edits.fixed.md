<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An answer to an edit in the network editor of the Studio no longer changes another network. A population or a projection
asked for just before another session or project was opened, or a file was read, was written into the network that was
open when the answer came, and saved with it. A file read late replaced that network, or the edits made while it was
read; it is not imported now, and the Studio says so. A projection is no longer added when its source or target has left
the network while the server answered: the network could not run with it. The Studio says when that happens.
