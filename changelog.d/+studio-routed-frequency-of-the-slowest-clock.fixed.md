<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Place and route in the Studio reports the frequency of the slowest clock. For a design with several clocks it
reported the last clock of the router's log, whatever its speed: a design whose slow clock reaches 35 MHz was
reported with the 228 MHz of its quick one. `critical_path` names the path of the same clock. Designs with one
clock are not affected.
