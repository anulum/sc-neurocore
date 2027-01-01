<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Miri and Kani on the core engine -->

# Miri and Kani on the core engine

`crates/core_engine` is the C-FFI surface that Python (`sc_neurocore._native.core_engine_bridge`)
and Go call for stochastic-computing arithmetic. Its packed operations take raw pointers, may
write their output over an input, and hand out buffers that the caller frees. Two jobs of the
engine workflow (`v3-engine.yml`) check it.

## Miri

The `miri` job runs the crate's tests under [Miri](https://github.com/rust-lang/miri) with the
repository's pinned nightly (`tools/toolchain_manifest.toml`) and `-Zmiri-strict-provenance`. Miri
stops on undefined behaviour: an out-of-bounds or misaligned access, a use after free, a pointer
used after the borrow it came from was invalidated.

Its first run found one such use in a test. The aliasing test took `buf.as_ptr()` and then
`buf.as_mut_ptr()` in one call, and the second borrow invalidated the first pointer before the
library read through it. The library's contract allows the output to alias an input; the test
now derives both pointers from one mutable borrow. `tests/test_tools/test_rust_miri_and_kani.py`
refuses that pattern in every tracked Rust file.

One test is left out under Miri: `a_stream_longer_than_the_memory_is_answered_and_leaves_the_register`
asks for more memory than any machine has. Miri ends the program at such a request and never tells the
program that the memory was refused. The ordinary test run of the crate covers this answer.

Locally:

```bash
rustup component add miri rust-src --toolchain nightly-2026-12-06
MIRIFLAGS=-Zmiri-strict-provenance \
  cargo +nightly-2026-12-06 miri test --locked --manifest-path crates/core_engine/Cargo.toml
```

## Kani

The `kani` job runs the [Kani](https://model-checking.github.io/kani/) model checker on the crate.
It installs `kani-verifier` 0.69.0 from crates.io with `cargo install --locked`, lets `cargo kani setup`
add the nightly that release needs, and runs `cargo kani` in `crates/core_engine`. The Kani project's
GitHub Action is not used: it runs `dtolnay/rust-toolchain@stable` and `actions/checkout@v3` inside it,
and the repository allows only actions pinned to a full commit, so the job could not start with it.
`crates/core_engine/src/proofs.rs` states each property as an ordinary function, and a
`#[kani::proof]` harness proves it for every input:

| Harness | Property |
|---|---|
| `sc_multiply_count_stays_within_the_frechet_bounds` | For every pair of `u32` words, the count of their AND lies in `[ones a + ones b − 32, min(ones a, ones b)]`. |
| `sc_mux_count_is_the_selected_ones_of_each_input` | For every triple, the MUX counts the ones of `a` under `sel` plus the ones of `b` outside it. |
| `sc_saturating_sub_removes_the_shared_ones` | For every pair, `a AND NOT b` has `ones a − ones (a AND b)` ones. |
| `sc_and_packed_writes_each_word_and_nothing_else` | For arrays of up to three words, with the output aliased to the first input or not, each of the first `word_count` words is the AND, and nothing else changes. |
| `sc_mux_packed_writes_each_word_and_nothing_else` | The same for the packed MUX. |
| `sc_popcount_packed_is_the_sum_of_the_word_counts` | For up to three words, the packed count is the sum of the word counts. |

Kani also checks every harness for undefined behaviour and for arithmetic overflow. The packed
properties are bounded to three words, so they do not cover longer arrays. The scalar
properties restate, on 32-bit words, what the Lean proofs in
[Lean proofs of the arithmetic kernels](lean_proofs.md) state for lists of bits of any length.

`cargo test` runs the same property functions on fixed and pseudo-random inputs, so the
properties are exercised in every Rust test run as well.
