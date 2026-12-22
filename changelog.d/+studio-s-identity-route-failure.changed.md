<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's identity route failure tests no longer replace the audit sink or the identity store functions; each
failure comes from a real state: an audit log path taken by a directory, a one-byte rotation limit that leaves a
request's authorisation recorded but not its outcome, an identity store that is no longer JSON, unknown
principals, blank roles and the last active administrator giving the role up.
