<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`OCVConfig` applies its factors to the cells and wires of signals and of the clock tree. The former commands named the
input ports, which OpenSTA refuses, and the two factors for the clock had no effect. `clock_net_early` and
`clock_net_late` are new. `SignoffGenerator.generate_sta_script` and `MultiCornerAnalysis.generate` take the factors in
`ocv`. A factor that is not a positive number, or an early one above its late one, is refused.
