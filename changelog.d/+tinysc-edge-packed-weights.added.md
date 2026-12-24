<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

TinySC can read packed masks exported by Python edge networks and generate
their right-shifting LFSR streams through `tinysc_riscv::edge`. The existing
Q8.8 weight reader and left-shifting encoder keep their original formats.
