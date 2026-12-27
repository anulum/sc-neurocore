<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.encoding.delta_encode` and `rank_order_encode` read integer signals of every width as they are. In small
types the differences wrapped round: a fall from 1 to 0 in `uint8` gave a spike at a threshold of 1, the change from
-128 to 127 in `int8` gave none, and in unsigned data a zero fired before every other value. Differences of 64-bit
integers are exact as well, and `rank_order_encode` takes boolean input, which ended in an error.
