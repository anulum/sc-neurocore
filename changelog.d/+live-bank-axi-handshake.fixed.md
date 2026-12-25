<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A generated live parameter bank answers an AXI4-Lite transfer only after it has taken the address and the data. It
raised `BVALID` and `RVALID` one clock before, so a host whose `BREADY` and `RREADY` are always high missed the
answer and waited for ever, and it did not take an address that arrived before its data. The ready lines are high
while the bank is idle; behind PCIe they tell on which clock a strobe is taken.
