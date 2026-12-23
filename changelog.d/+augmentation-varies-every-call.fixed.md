<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Every call of a `SpikeAugment` gives another variant. Each call started the random stream again, so all samples of all
epochs were moved, dropped and disturbed in the same places. An object with the same seed repeats the variants in the
same order. Tutorial 57 is written again and no longer names accuracies that nobody measured.
