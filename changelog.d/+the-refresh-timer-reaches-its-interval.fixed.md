<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The refresh timer of `generate_drift_compensator` counts to its interval. The counter had 32 bits while the default
interval of 50 days needs 49 at 100 MHz, so the refresh of the weights never came. The counter now has as many bits as
the interval needs, and the refresh comes after exactly the stated number of clocks; it came one clock late. A
tolerance or a clock that is not positive and finite is refused, and so is a drift below zero, which was taken for
none; the drift is a size without a direction. The three compensation methods share this timer, and the description
says so.
