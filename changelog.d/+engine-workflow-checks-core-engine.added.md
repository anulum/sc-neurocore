<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The engine workflow checks the core engine's C-FFI surface (`crates/core_engine`) with Miri and Kani. The
`miri` job runs the crate's tests under Miri with the pinned nightly and strict provenance; its first run found
undefined behaviour in the aliasing test, which took a shared and then a mutable pointer to one buffer, and the
test now derives both from one borrow. The `kani` job proves the properties of `src/proofs.rs` for every input:
the Fréchet bounds of `sc_multiply`, the counts of `sc_mux` and `sc_saturating_sub`, and what the packed AND,
MUX and population count write for arrays of up to three words, aliased or not. `cargo test` runs the same
properties on sampled inputs, `docs/formal/rust_verification.md` describes both, and
`tests/test_tools/test_rust_miri_and_kani.py` holds the jobs to their pins and refuses the pointer pattern Miri
found in every tracked Rust file.
