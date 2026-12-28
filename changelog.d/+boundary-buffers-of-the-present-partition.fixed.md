<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`BoundarySyncProtocol.init_buffers` replaces the buffers of the former partition. Edges that no longer cross a boundary
used to keep theirs, so `num_buffers` could be higher than the returned count.
