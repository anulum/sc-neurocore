<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`tools/run_full_cov.sh` runs every batch of its shard, names the red ones at the end and exits 1. It stopped at the first
red batch, which hid the red tests of the batches behind it. An interrupt still ends it at once.
