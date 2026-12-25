<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The names of nodes, the labels of populations and the text of equations stay inside the comments of the generated
Verilog. A character without a printed form, and the backslash, is written there as its hexadecimal code, for example
`\x0a`, so an equation over two lines gives a module that tools read. `hdl_gen.comment_text` does this for generators
of your own. The comments of the weights and of the values per neuron begin with a word of the generator, not with a
name. Generate a circuit again when its names come from a file that you did not write.
