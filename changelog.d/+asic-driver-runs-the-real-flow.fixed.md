<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`run_asic_flow.sh` runs the ASIC flow of the package with the real tools and the real process files. It used to map
the logic to five invented cells, which it saved under the file name of the SKY130 library, left the registers without
a cell and never started OpenROAD. `--target` works, and `--top`, `--process`, `--clock-mhz`, `--output` and the names
of the steps are new. The documented `--docker` never existed and is no longer described.
