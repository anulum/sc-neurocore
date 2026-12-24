<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The engine workflow checks every combination of the crates' features, runs the tests with cargo-careful, runs the native
recording readers under the address, thread and undefined-behaviour sanitizers, and holds the measured line coverage of
fifteen Rust packages. Loom checks how the threads of a supervised run take over, stop and report.
