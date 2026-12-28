<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A page of the Studio that came over plain http from another machine stayed empty, because it asked the browser for an
identifier in a way that a browser offers only over https or on the same machine. It makes its identifiers from random
bytes now, so such a page opens and saves its sessions. The jobs of a network and the import of recordings still need
https or the same machine, because a browser computes no digests elsewhere.
