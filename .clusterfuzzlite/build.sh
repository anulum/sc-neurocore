#!/bin/bash -eu
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ClusterFuzzLite build: every cargo-fuzz target of engine/fuzz, optimised, with debug assertions
# The engine's maintained targets live in engine/fuzz, the ones fuzz.yml runs; cargo fuzz runs from the engine
# crate, as it does there.
cd "$SRC/sc-neurocore/engine"
# OSS-Fuzz links Rust with clang and the image's GNU ld, which keeps every function the
# sanitizer-coverage tables reference, so the engine's unused PyO3 glue survives and its
# Python symbols are missing at link time. rust-lld, which fuzz.yml links with through the
# nightly's default, removes that glue; select it here as well.
export RUSTFLAGS="${RUSTFLAGS:-} -Clinker-features=+lld -Clink-self-contained=+linker -Zunstable-options"
cargo +nightly-2026-12-06 fuzz build -O --debug-assertions
for target in $(cargo +nightly-2026-12-06 fuzz list); do
  binary=$(find fuzz/target -path "*/x86_64-unknown-linux-gnu/release/$target" -type f | head -n 1)
  test -n "$binary"
  cp "$binary" "$OUT/"
done
