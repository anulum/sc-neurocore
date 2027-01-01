<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Strict thresholds for changes in a floating signal
-->

The delta encoder now distinguishes a change just over the threshold
from an exact tie even when both round to the same floating-point
value. A rise and the corresponding fall give the same decision.
