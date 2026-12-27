<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout `change_point_detection` compares each bin with a baseline before it, allows for half a
standard deviation and returns the bin in which the new rate began. It took mean and deviation from the whole
recording, the change included: 200 bins of a steady rate gave about 23 changes, now about one, and one step of the
rate gave 18. New parameters are `allowance` and `baseline_bins`, and `threshold` is 5 standard deviations instead of
3. `burst_detection` no longer depends on the place of a burst when an interval is as long as the limit.
