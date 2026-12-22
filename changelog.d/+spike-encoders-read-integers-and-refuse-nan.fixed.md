<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`delta_encode` compares integer signals without wrap-around. A fall in `uint8` data counted as a rise of up to 255.
`rate_encode`, `latency_encode` and `delta_encode` refuse values that are not finite; `latency_encode` gave a NaN the
spike of the strongest input. A window without a step and an unusable `tau` or `threshold` are refused.
