<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`CorticalColumn.active_backend` names the backend that multiplies the synapses of a column with its spikes. With
`backend="auto"` it is the first native one that the host has, and `"python"`, which is SciPy, for every column
without stacked matrices.
