<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.evo_substrate.genomic_distance` returns the same double with and without the native core
`evo_substrate_core`. The NumPy path added the 19 terms with `numpy.mean`, whose order of additions differs from
that of the native core, so the last bits of a distance differed for about four pairs of genomes in ten, and a
genome exactly at the species threshold could be grouped differently. Both now add from the first gene to the last.
The hosted test runs build the native core, so its distance and the comparisons of the evolution runners in Rust,
Go and Mojo run there too.
