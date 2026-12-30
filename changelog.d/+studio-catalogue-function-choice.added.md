<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio lets you choose function units (`v2`, the default) or lookup tables (`lut-v1`) for a catalogue model.
Projects and sessions keep the choice. Generated RTL and its C reference use the same setting, and the compile
record names it. Use `hardware-path --function-lowering lut-v1` to reproduce a table circuit on the command line.
