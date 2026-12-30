<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Yosys can now map designs in headless builds with long temporary paths.
On Linux the runner and generated Makefiles also handle spaces in `TMPDIR`.
This includes designs mapped inside formal checks for safety evidence.
On timeout the Python runner stops the ABC mapper and lets SymbiYosys
stop its own Yosys processes and solvers on POSIX.
Studio preserves source coordinates in the routed netlist without the
installation directories. The HDL generator, AER, ADC and DCLS benchmarks
read whole-design cell totals from Yosys 0.33 and 0.70.
