<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An identity file written before `local` was reserved no longer brings it
back: a service account or browser user whose principal id is `local`
does not authenticate. The trash listing applies the same owner rule as the
store, so a workspace without an owner no longer shows its name and
restore token to a non-administrator in the deleted list.
