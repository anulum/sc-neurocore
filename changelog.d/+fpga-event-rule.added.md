<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`equation_to_fpga` takes `detection="crossing"`, so that a model without a reset gives one spike for each time its
condition begins to hold, in the neuron and in the Verilog module alike. The default stays `"level"`.
