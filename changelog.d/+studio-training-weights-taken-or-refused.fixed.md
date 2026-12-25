<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Training view of the Studio says what became of weights given to a run that goes on: before which epoch the run took
them, or why it refused them. It showed "attach_requested" for good, also after a refusal. The event stream of a run in
a process of its own carries `attach` and `attach_rejected`, as its manual says; it left them out.
