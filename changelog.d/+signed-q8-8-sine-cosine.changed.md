<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Signed Q8.8 sine and cosine RTL now registers shifts before accumulation.
A smaller range reducer preserves all 65,536 signed input results per
function and the 83-edge latency. On the UP5K SG48 with unconstrained
pins and seed 1, the estimated clocks rose to 37.10 and 38.95 MHz.
Each design uses 1,057 packed logic cells, down from 1,115. Both
estimates remain below the 100 MHz target.
