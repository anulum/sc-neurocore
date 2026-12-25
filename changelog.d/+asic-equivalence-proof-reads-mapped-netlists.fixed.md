<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The equivalence script of the ASIC flow (`LECGenerator`) works on synthesised and routed netlists. The former script
refused library cells and asynchronous resets, even in an unchanged copy, and it accepted registers that start with
opposite values. Pass the process as second argument, so that the script reads the functions of its cells.
