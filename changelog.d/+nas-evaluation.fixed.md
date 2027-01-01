<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCNASNetwork`: evaluation repeats itself. `SCMixedOp` drew random weights for its candidates also in evaluation mode,
and a candidate clipped its values to the range of a stream only in training, so a searched network was evaluated as
another network than the one that was trained.
