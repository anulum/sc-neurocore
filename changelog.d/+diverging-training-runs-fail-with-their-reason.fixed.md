<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio training run whose weights are no longer finite, or whose firing threshold is no longer
finite and above zero, ends as failed, names what happened and advises a lower learning rate. A
spiking run used to end as completed and to store weights of NaN, a conversion run used to fail
with "Studio job failed." only. A learning rate above 3.4e37, whose first step no 32-bit weight
can hold, is refused before the job is made.
