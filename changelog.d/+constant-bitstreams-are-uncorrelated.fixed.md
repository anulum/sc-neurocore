<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`correlation_matrix`, `pairwise_correlation_penalty` and `estimate_bitstream_statistics` treat a constant stream as
uncorrelated and send no gradient to it. Two constant streams had the correlation 0 or 1 depending on the rounding of
their mean, and a saturated stream received gradients of several millions. Double-precision streams keep their
precision in the first two.
