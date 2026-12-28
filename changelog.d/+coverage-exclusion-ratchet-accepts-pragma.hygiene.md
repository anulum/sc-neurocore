<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The coverage exclusion ratchet accepts a pragma the owner licensed before it was written. The licence is
recorded first, in a commit of its own, under `licences_pending` of `tests/fixtures/coverage_exclusions.json`:
the pragma's file, enclosing function and code digest, the ruling's text and UTC time and where its record is kept.
An added pragma, licensed entry or excluded line that matches a licence of the base inventory is not refused for
it. Licences are read from the base only, so a candidate can never license its own exclusion. The contract test
holds every pending licence to a recorded ruling, refuses one that is already a pragma and one left unconsumed
for more than 14 days. The first licence, from the owner's ruling of 2026-12-16, covers the recording upload
write-progress guard.
