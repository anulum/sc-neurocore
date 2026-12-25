<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`run_asic_flow.sh` needs `PDK_ROOT`, writes to `build/asic/<top>` in the current folder instead of the package folder,
and takes a source file only after `--target`, together with `--top`.
