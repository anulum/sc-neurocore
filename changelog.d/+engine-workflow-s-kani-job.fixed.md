<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The engine workflow's `kani` job could not start on its first run: the Kani GitHub Action runs
`dtolnay/rust-toolchain@stable` and `actions/checkout@v3` inside it, and the repository allows only actions
pinned to a full commit. The job now installs `kani-verifier` 0.68.0 with `cargo install --locked`, runs
`cargo kani setup` and then `cargo kani` on `crates/core_engine`, and a test refuses the action in every
workflow.
