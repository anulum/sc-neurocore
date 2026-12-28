<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's storage finish handler, `platform/storage_finish.py`, leaves the coverage omit list and is measured
by the full-suite gate; the omit pattern that covered it is narrowed to the other files it held. New tests hold
a recording job's finish to the bytes it declared: content unlike its digest is refused as `bytes` and a
different artefact already at the path as `conflict`, in both cases with the job left running and the sealed
bytes untouched. A recording larger than the general artefact budget is sealed within the job's own admitted
ceiling, an ordinary job keeps the general budget, and a finish for a job the authority does not hold reads no
recording ceiling.
