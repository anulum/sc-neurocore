<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The NIR interchange and NIR graph benchmark records (`benchmarks/results/bench_nir_interop.json`,
`bench_nir_graph.json`) are measured again on 2026-12-09. Both bind the bytes of
`src/sc_neurocore/nir_bridge/__init__.py`, whose doctest example changed, so the check of the interchange
record failed in the installed-interoperability CI lane. Every path still produces identical spikes and the
generated hardware is still byte-identical; the graph comparison now measures 47.61% median parsing and
lowering overhead against the parent on a loaded shared workstation, and `docs/guides/nir_integration.md`
quotes it.
