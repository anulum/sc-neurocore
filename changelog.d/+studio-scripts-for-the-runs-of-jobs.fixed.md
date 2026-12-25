<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`POST /api/codegen` exports the script of a run as long as a job computes, up to 2 000 000 steps. It refused every run
above 100 000 steps with the advice to submit a job, although it computes only the first step and no job writes a
script. The script of such a run states its step limit and has the digest of the job.
