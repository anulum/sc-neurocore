<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikingPID.step_spike` lets the population of the derivative part fire. It took the rate from the difference between the
new error and itself, so these neurons were always silent. The rate is now a tenth of the derivative part that `step`
adds to its output; the two other populations fire as before. The pages say what the controllers compute, and no longer
name an FPGA export and hardware figures that do not exist.
