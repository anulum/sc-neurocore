<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio administrator who changes the roles or the active state of an account without naming `expires_at_utc` no
longer makes it permanent: the stored expiry stays, and `null` removes it. The former update took a missing field for
`null`, so an expired service token or browser user worked again after any other change.
