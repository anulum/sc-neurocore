<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

ClusterFuzzLite fuzzes the engine continuously: `cflite.yml` builds every cargo-fuzz target of `engine/fuzz/` with
AddressSanitizer in the OSS-Fuzz Rust image (pinned by digest, with the nightly `fuzz.yml` uses), fuzzes the
targets each engine or fuzzing change affects for ten minutes, and every target for an hour each week.
`.clusterfuzzlite/build.sh` copies every target `cargo fuzz list` names, so a new target is fuzzed at once.
`SECURITY.md` now states that fuzzing covers every engine change.
`.clusterfuzzlite/build.sh` links with rust-lld, as `fuzz.yml` does through the nightly's default: OSS-Fuzz's
GNU ld keeps the functions the coverage tables reference, so the engine's unused PyO3 glue would need Python's
symbols.
