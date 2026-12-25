<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A save of a Studio project answers with the same digest of its state, `state_sha256`, as the history and the comments.
It was computed from another text form of the state, so it never matched them, and a reviewer who compared the two saw
a difference where there was none. Loading a project now answers with the digest too. `project_sha256` is unchanged.
