<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A design whose `$display` text is no UTF-8, such as `$display("\351")`, is synthesised in the Studio. Yosys prints the
text, and the Studio stopped at the first byte it could not decode although the netlist was complete.
