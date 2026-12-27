<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A `CorticalColumn` with `use_block_csr=True` and `n_delay_bins=1` has its synapses. Its cells used to receive the
background alone, because the matrices of a single delay group stayed empty. A small column is also built when two of
its populations have no synapse between them; it used to end in an `IndexError`. Columns with other settings keep
their seeded results.
