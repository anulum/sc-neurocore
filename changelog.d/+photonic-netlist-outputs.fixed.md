<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`PhotonicEmitter.emit_lumerical_netlist` connects the output of every node to its signal, so that the inputs that read
it have a driver. It refuses a node of a type that it cannot draw and a node with more inputs than the component has
ports; both were left out of the netlist without a word.
