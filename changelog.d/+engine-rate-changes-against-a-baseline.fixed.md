<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the Rust engine `py_change_point_detection` compares each bin with a baseline before it, as the Python function
does, and returns the bin in which the new rate began. It took mean and deviation from the whole recording: 200 bins
of a steady rate gave about 22 changes, now about one. New parameters are `allowance` and `baseline_bins`,
`threshold` is 5 standard deviations instead of 3, and a train without a bin after the baseline raises `ValueError`.
`py_burst_detection` no longer depends on the place of a burst when an interval is as long as the limit, and
`py_response_onset` no longer takes a value at the limit for an onset.
