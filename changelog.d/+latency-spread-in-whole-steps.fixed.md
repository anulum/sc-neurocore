<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Latency spreads beyond the integer range
-->

The latency encoder accepts a spread in whole steps above the integer
range of a tensor, just as it does the same spread in floating point.
It avoids work on out-of-window spikes when the spread fits the window.
