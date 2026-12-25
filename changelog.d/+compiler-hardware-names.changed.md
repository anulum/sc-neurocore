<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The compiler now rejects 155 more Verilog and SystemVerilog keywords
as module, layer and bare port names. For example, rename a module
called `cell` to `Cell`. An equation state called `cell` still works.

The equation compiler, the C and Rust kernels and the Studio precision
comparison now refuse the state names `o`, `ist`, `esign`, `eassign`,
`efault`, `isable` and `efparam`. Adding the derivative prefix `d` would
produce a reserved wire name. The software paths apply the same rule
even when they emit no wire. The kernels also reject state fields that
are keywords in their target language.

The equivalence miter now compares its reset counter with a threshold
of the same width for every reset duration from 1 to 255 clocks.
