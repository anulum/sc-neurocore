<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout `conditional_intensity` counts only spikes before each step; its window had been centred and
knew later spikes. `isi_hazard_function` divides by the intervals that reach the start of a bin and not its end, so a
regular train gives 1 per step instead of 1e47 Hz. `renewal_density` counts every later spike and not only the next
one, so a Poisson train gives 1 at every time.
