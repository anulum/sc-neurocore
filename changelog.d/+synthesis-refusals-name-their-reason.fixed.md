<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`POST /api/synth/terminal` says what is wrong with the records of a selected RTL source, with HTTP 422. A co-simulation
that is not bit-exact, a digest that does not match or a number that no float can hold ended in HTTP 500 before, and the
job history kept a failed job that only said "Studio job failed." The records are checked before a job is admitted now.
`/api/synth/run` and `/api/synth/multi-target` refuse a source text, and `/api/synth/pnr` a path, with half of a
surrogate pair; that was HTTP 500 as well. The check is public as
`sc_neurocore.studio.selected_rtl_evidence.selected_rtl_chain`.
