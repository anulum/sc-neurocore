<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_async_fifo` works with `DEPTH_LOG2 = 1`, which holds two words. Its full flag selected bits that do not exist at
this depth, so Icarus refused the source and Yosys went on with an undefined bit. A smaller value now fails at
elaboration in every tool, with a message that names the parameter.
