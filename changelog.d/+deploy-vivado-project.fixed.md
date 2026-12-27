<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The script that `sc-neurocore deploy` writes for Vivado (`artix7`, `zynq`) names files and devices that exist. It
searched for `hdl/*.v` where no such file lay, which stops Vivado, spelled the devices in a way that Vivado does not
know (`xc7a100t-1csg324`), and with a relative output folder put the project into a second folder of that name below
the first. It now adds the generated neuron, names `xc7a100tcsg324-1` and `xc7z020clg400-1`, and works in its own
folder. `hdl/` holds the thirteen Verilog modules of the package instead of a copy of its Python files; an `ice40`
project gets the dense layer for that family. Vivado itself was not run for this change.
