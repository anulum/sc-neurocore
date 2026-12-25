<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A review thread stays on one state of a revision. When the file of a stored revision was changed by hand, Studio still
accepted a reply to a comment on the former state, and one thread then spoke about two states. Such a reply is refused
with HTTP 409 and `workspace_review_state_changed`. A comment can also state the digest that its author read, as
`state_sha256`, and is refused in the same way when the revision holds another state.
