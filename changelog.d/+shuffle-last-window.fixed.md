<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ShufflingDecorrelator` keeps the number of ones also when the window does not divide the length of the stream. The last
window was filled up with zeros, shuffled and cut, so ones could fall away: of 100 ones with a window of 16 some became
zeros. Streams that the window divides come out as before.
