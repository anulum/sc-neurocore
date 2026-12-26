<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

With the engine installed, `SCOptimizer.optimize_annealing` reported a bitstream length of 0, the decorrelator
and the mode `auto` and a latency of 0 for every layer, so that its result could not be built. It names the
design that the engine chose. The engine also ignored `bitstream_options`, `decorrelators` and `modes` when a
caller had changed them; such a search now runs in Python.
