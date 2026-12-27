<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ReservoirMetrics` holds `branching_ratio`, the number of spikes of the next step that appear or vanish when the spike
of one neuron does. `criticality_error` is its distance from 1 and no longer the distance of the firing share from one
half. `AutoCriticalReservoir` refuses sizes, shares and inputs without a meaning.
