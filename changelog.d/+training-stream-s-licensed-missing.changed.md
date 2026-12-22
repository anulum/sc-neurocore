<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The training stream's licensed missing-job check now has its invariant test: a known record with no in-process
job streams heartbeats, a started in-process job streams to its completed event, and only a job unknown to both is
refused as missing. Every terminal ledger status is streamed as its terminal event, read from the status set itself,
and the display projection's empty-bucket test asserts the reported bucket bound instead of recomputing the edges.
