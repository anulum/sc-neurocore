<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Compiler and formal verification tests now allow more time for compilation,
simulation and proofs on busy hosts. The 64-bit Connor-Stevens test keeps
its full trace comparison, including the generated C kernel. Tests that
check deadline handling still interrupt the tool and verify the outcome.

Verilator checks the generated synchronous and address-event modules with
the same dense layer used for simulation. The RTL now makes the seed width,
signed voltage difference and fixed-point wraparound explicit.
