<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Xilinx 7-series synthesis now covers 50 designs across eight parallel jobs. Run one part with
`python tools/yosys_synth.py --shard 1/8` and combine numbered reports with `--merge DIR`. Each report identifies
non-default settings and the trained SHD network when used. The runner removes temporary files after each design.
Only a missing sv2v converter can be skipped with `--allow-skips`.
