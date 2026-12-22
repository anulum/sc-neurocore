<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Clocked CORDIC units use narrower shift controls. Sine and cosine also
combine phase rounding and sign correction. On the iCE40 UP5K at Q8.8,
the routed estimates rose from 26.41 to 30.52 MHz for sine, 25.87 to
31.03 MHz for cosine and 25.10 to 29.95 MHz for arctangent. Transaction
latency is unchanged. All three remain below the 100 MHz target.
The generated gain constant now has an explicit width so Verilator also
accepts rotation units with more than 32 bits of internal precision.
