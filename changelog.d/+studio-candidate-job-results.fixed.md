<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio now distinguishes a review without reference tests from a passing
review, including when reopening older jobs. Studio rejects null state bounds
before starting a review and checks simulation traces and reference
measurements against the submitted job. The panel distinguishes missing
measurements from values outside the bounds and shows where a run
diverged. The job list keeps the finished status even when an older history
response arrives late. Studio also rejects graph summaries that include a
result reserved for an individual job.
