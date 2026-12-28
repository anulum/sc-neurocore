<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The check of the Rust documentation no longer drives a computer out of memory. It compiles the dependencies of the engine,
Z3 among them, and used to start one compiler per processor whatever memory was free. Now it starts no more than the
available memory holds at 2 GiB each. A number in `CARGO_BUILD_JOBS` still decides.
