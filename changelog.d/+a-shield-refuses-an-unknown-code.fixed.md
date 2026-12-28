<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`QecShield` returned its input unprotected when the name of the code was unknown, `"surface"` included. It now refuses such
a name and points to `SurfaceCodeShield`. It also refuses an even number of copies, which can end in a tie.
