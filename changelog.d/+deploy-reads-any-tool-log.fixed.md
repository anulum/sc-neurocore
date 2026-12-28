<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The synthesis flow of `sc-neurocore deploy` and `compile --synthesize` reads a tool log that is no UTF-8. Yosys repeats
the text of `$display`, and `run_auto_synthesis` ended with a decoding error on such a design.
