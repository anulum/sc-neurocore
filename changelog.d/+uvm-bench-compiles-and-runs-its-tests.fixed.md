<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The UVM generator writes a test bench that a SystemVerilog compiler accepts. Before, the scoreboard declared variables
after statements, and no file said where the UVM classes come from. The corner-case test now sends zeros and ones, where
the zeros were overwritten before they were sent; the LFSR test sends the bits of its shift register, which it had
computed and dropped; every test of `regression.list` exists; and the bench sends nothing during the reset.
