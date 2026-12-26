<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SleepStageDetector` sums the power over each frequency band, as the stage signatures ask for. It took the
mean before, which made wide bands count for too little. For noise with exactly the band shares of a
signature it found 944 of 1500 stages before and finds 1255 now. A constant offset of the signal no longer
counts as delta power. Sleep reports change accordingly.
