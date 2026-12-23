<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`PINGCircuit` loads Julia only for `backend="julia"`. Building a circuit with any other kernel
resolved a Julia environment, and installed one on a machine without it. The example of
tutorial 24 passed an argument that `step()` does not take; it runs now.
