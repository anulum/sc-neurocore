<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`IhNeuron`, `PersistentNaNeuron`, `SKNeuron` and `TTypeCaNeuron` answer a current that carries a rate beyond the range of
a float with the `ValueError` of every other refused candidate, no longer with an `OverflowError`. Accepted runs give the
same bits, and the replay packs of release 4.3.0 of these models still replay.
