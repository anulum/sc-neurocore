<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Round robin and earliest deadline first go on from one scheduling window to the next. Every window used to begin with
the first tenant again, so short windows left the others without cycles. A time quantum below one cycle is refused; it
used to hang the caller.
