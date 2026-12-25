<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A generated live parameter bank latches a range trap only when an update is requested. It judged the staged word on
every clock before. Selecting a narrow bank after an update of a wide one therefore raised a false trap, so the
generated drivers reported a hardware trap for a valid word, and a range trap could not be cleared while its word
was still staged.
