<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

When CIRCT cannot verify or export a module, the previous MLIR, Verilog and manifest now stay together.
An export with no Verilog module also fails. The first failed attempt still leaves the MLIR for diagnosis.
Verilog source locations use the file name so they stay useful when the bundle moves.
The emitter rejects unsupported operations before writing the bundle so its counts agree with the graph.
Without lowering, an unchanged source and manifest keep their timestamps.
