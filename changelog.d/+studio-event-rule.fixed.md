<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The Hodgkin-Huxley and FitzHugh-Nagumo templates of Studio count one spike each time the voltage reaches the threshold.
They counted every step above it: 393 spikes instead of 4, and 880 instead of 8, and twice as many at half the time
step. Typed equations state the rule in the line `# detection: crossing` or `# detection: level`; runs, analyses, the
compiler, projects, replay packs and exports follow it. Work saved earlier keeps the rule it was counted by.
