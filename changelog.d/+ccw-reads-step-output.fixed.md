<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — CCW step metadata
-->

`generate_ccw_metadata` now takes the modulation depth and offset from
the coherence and synchronisation of the current SCPN step. It also
reads mapped scalar fields from layers without a coherence field and
retains the names used by callers that read `scpn_metrics`.
