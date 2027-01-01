<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The screening labels of `safety_cert` say when there is none: `FMEDA.max_achievable_sil`, `ReliabilityMetrics.pfh_sil`
and `ProofTestCoverage.dc_to_sil` return `None` instead of SIL 1 for values that are too low, and
`HFTAssessment.required_hft` returns `None` where IEC 61508-2 allows no architecture, not a tolerance of 2. A failure
rate of exactly 1e-8, 1e-7 or 1e-6 per hour belongs to the lower level, and class B of IEC 62304 asks for an
architectural design.
