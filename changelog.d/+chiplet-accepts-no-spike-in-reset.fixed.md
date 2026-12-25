<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The generated chiplet package accepts no spike while a die is still in reset. `die_<d>_spike_ready` was high
from the moment `rst_n` rose, although the die took its first spike only two clock edges later, so spikes sent
at once were lost.
