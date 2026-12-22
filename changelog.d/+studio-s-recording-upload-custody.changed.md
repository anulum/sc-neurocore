<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's recording upload custody, `platform/recording_uploads.py` and `platform/recording_upload_state.py`,
leaves the coverage omit list and is measured by the full-suite gate. New tests reach every refusal of the
staging authority: a closed authority, an upload without an actor, invalid chunk offsets and sizes, chunks or
discards while admission holds the bytes, pins without a pending-job lookup or across uploads, and seeds asked
for by the wrong job. A chunk cut short by a real `RLIMIT_FSIZE` limit in a child process leaves the staging
file at its acknowledged length, and the same chunk is accepted once the limit is lifted. A staging stream whose
write stores nothing, returning 0 or `None`, ends the attempt after one write instead of looping, and an upload
whose file cannot be restored is dropped.
