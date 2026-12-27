<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc-neurocore deploy` and `compile --synthesize` let Yosys and nextpnr take the time that a design needs. They ended
each after 300 s and the packer after 60 s, so a larger design, or any design on a slow or busy computer, failed
without a fault of its own. `--timeout-seconds` sets a limit for each tool when you want one. The size of the circuit
is now shown for every version of Yosys: with 0.70 the number of cells was missing, and with 0.33 some forty lines
about the modules of the iCE40 library stood before it.
