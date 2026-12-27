<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc-neurocore benchmark` runs the quick mode of `benchmarks/benchmark_suite.py`. It handed the script to pytest with an
option of a plugin that no part of the package installs, so it ended with a usage error. Outside a source checkout,
`sc-neurocore benchmark` and `sc-neurocore preflight` name the directory that they need.
