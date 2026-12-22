<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The engine workflow scans every crate of the repository for unused dependencies with cargo-machete 0.10.1
(the vendored `rayon-core` aside). A finding is reviewed, never removed automatically: `libz-sys` stays as
the switch to flate2's static zlib, and `rand` and `rand_chacha` of `crates/core_engine`, unused since the
crate was added, stay listed for a review that decides between wiring and removal. The workflow now also
runs for changes to `fuzz/` and `tools/rustdoc_symbols/`.
