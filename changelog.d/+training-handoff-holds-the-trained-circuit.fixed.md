<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The handoff directory of a stochastic-backpropagation run holds the circuit of the trained product: two generated
stream sources, a ROM with the weights in Q1.15 and a top module that counts the ones of the product. Its Verilog
modules were empty. Its SC-NIR document has the two streams with a source; the product is the output of the top module.
