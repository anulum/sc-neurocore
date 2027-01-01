<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The learning-rate schedulers refuse a schedule without steps. `CosineScheduler` with no steps and
`WarmupCosineScheduler` with a warmup as long as the whole schedule divided by zero in the middle of a training run.
