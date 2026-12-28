<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The members of 25 protocols are abstract, among them those of the closed-loop
decoder and feedback, the quiescence check, the metrics of a folded circuit and
the Studio job service. A class
that names such a protocol as its base and leaves a member out can no longer be
created; it answered `None` before.
