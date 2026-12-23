<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The synchroniser registers in `hdl/sc_cdc_primitives.v` carry the attribute `ASYNC_REG`. Vivado places the two
registers of a pair next to each other because of it. Without the attribute it could place them far apart, which left
the first one less time to settle.
