<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Mojo build environment's lock moves from conda-forge Python 3.15.2 to 3.15.3. conda-forge published
3.15.3, which voided the eight reviewed advisory records held for 3.15.2 and turned the lock audit red.
CPython 3.15.3 carries the fixes of seven of those advisories. The advisory database knows one of them, so
that record is removed; it still lists only 3.16.0 for the other six, so the scanner keeps reporting them.
A third reason for a reviewed record, `backported_fix_present`, accepts such a finding for at most two weeks
while the installed file equals the file of the one release commit that contains the fix. One
unreleased-fix record remains, for CVE-2026-19552 (`ssl.get_server_certificate`, rated negligible), whose
fix is on CPython's main branch only. Python 3.15.3 needs SQLite 3.55.0, so the ICU-enabled SQLite pin moves
to build `hf739112_0` of 3.55.0. When the conda audit refuses a lock it now writes one line naming each
blocked finding and each record nothing matched; before, a job log said only that the lock had not passed.
