<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Digital twin fixed-point limits
-->

The digital twin now limits weights before scaling them to fixed-point
codes. A positive 16-bit integer of 128 used to become negative in Q8.8.
The result now reaches the positive limit. The twin rejects non-finite
and complex inputs and grids too wide for the host to represent.
