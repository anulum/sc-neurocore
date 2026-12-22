<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's recovery tests pin two boundaries: a stored worker process group of 0 is refused as an invalid identity
before any probe, because `killpg(0, ...)` addresses the caller's own group, and an operator asking about a running
process job gets no reservation hold.
