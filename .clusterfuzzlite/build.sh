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
cargo +nightly-2026-12-06 fuzz build -O --debug-assertions
for target in $(cargo +nightly-2026-12-06 fuzz list); do
  binary=$(find fuzz/target -path "*/x86_64-unknown-linux-gnu/release/$target" -type f | head -n 1)
  test -n "$binary"
  cp "$binary" "$OUT/"
done
