<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`train_epoch` and `evaluate` refuse a number of time steps below one, a loader without samples and samples with NaN or
infinity. `evaluate` returned a plausible loss and accuracy for zero steps and for NaN without computing anything; an
empty loader ended in a division by zero. Batches whose memory is out of order, such as images with turned axes, are
flattened as well.
