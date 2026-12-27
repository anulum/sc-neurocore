<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.benchmarks.compute_metrics` counts activation sparsity and synaptic operations as NeuroBench defines
them. It used to divide the spikes by the number of parameters, so a report showed 99.98 % silence where 98.42 % was
right, and it multiplied them with the parameters per time step. The sparsity now needs the new argument `neurons`,
the synaptic operations the new argument `connections` (weight matrices with the activity of their inputs); without
them both values are `None` and the report leaves them out. More spikes than the neurons can fire are refused.
Reports written before with these two values should be computed again.
