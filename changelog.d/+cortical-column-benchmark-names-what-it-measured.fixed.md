<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`benchmarks/bench_cortical_column.py` records which backends of the cortical column it measured. It named all five as
used, also those that the host lacks, and it counted runs of SciPy as runs of Julia, Go, Rust or Mojo when the column
had no stacked matrices. An absent backend is recorded with the reason now, a native one is measured only with stacked
matrices, and a run whose firing rates differ from those of SciPy ends the program with status 4. `--output` and
`--largest-scale` allow a short run that leaves the stored record alone.
