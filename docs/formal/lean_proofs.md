<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Lean proofs of the arithmetic kernels -->

# Lean proofs of the arithmetic kernels

`formal/lean/` is a Lake project pinned to Lean 4.37.1 (`formal/lean/lean-toolchain`). It uses
Lean's core library only. The `lean-proofs` job of `ci.yml` builds it with warnings refused
(`lake build --wfail`), re-checks every declaration with the bundled `leanchecker`, and the build
gate requires the job. Locally:

```bash
cd formal/lean
lake build --wfail
lake env leanchecker
```

## What is proved

Each proof is about an integer or bit-list function that restates a function of the package. The
proofs cover that function as stated; they do not cover the Python interpreter, the Rust engine's
word packing or the generated hardware that run it.

| Lean module | Package function | Theorems |
|---|---|---|
| `SCNeuroCore.Saturate` | `compiler.function_units.saturate(value, data_width)` | `low_le_saturate`, `saturate_le_high`: the result lies in `[-2^(w-1), 2^(w-1) - 1]`; `saturate_of_mem`: an in-range value is returned unchanged; `saturate_saturate`: saturating twice changes nothing; `saturate_mono`: order is preserved; `q8_8_range`: the 16-bit range is `[-32768, 32767]` |
| `SCNeuroCore.ShiftRound` | `compiler.function_units.shift_round(value, shift)` for `shift < 0` | `roundShiftRight_error`: scaled back by the step `2^s`, the result lies in `(value - 2^(s-1), value + 2^(s-1)]`, so the shift rounds to the nearest step with ties up; `roundShiftRight_multiple`: a multiple of the step is shifted exactly |
| `SCNeuroCore.Bitstream` | `_native.core_engine_bridge.sc_multiply`, `sc_mux`, `sc_popcount` | `ones_le_length`: a count never exceeds the stream length, so a decoded unipolar value lies in `[0, 1]`; `ones_and_frechet`: the count of an AND product lies in `[ones a + ones b - n, min(ones a, ones b)]` for any correlation of the inputs; `ones_mux`: a multiplexed stream counts the ones of the first input where the select bit is set plus the ones of the second where it is clear |

The bitstream proofs are about the counts of fixed bit sequences. They do not state the expected
value of a random stream.

## The safety bounds

The same build compiles `src/sc_neurocore/formal/proofs/safety_bounds.lean`, the file the
[`FormalProofEngine`](../api/formal.md) checks at run time where Lean is installed. Its 23
theorems are described on that page, among them the SC precision bound
`4·k·(N−k) ≤ N²` and the OR-addition envelope, both proved in core Lean.
The engine asks Lean by itself on which axioms each of the 23 theorems rests. The job tests that
check on the same Lean, with files whose proof is left out, rests on a foreign axiom or does not
elaborate (`formal/lean/tests/test_proof_engine.py`).

## Axiom record

`formal/lean/SCNeuroCore/Axioms.lean` records, for every theorem and axiom of both libraries,
the axioms `#print axioms` reports, and each record fails the build on any difference:

- every theorem of both libraries rests only on Lean's standard axioms (`propext`,
  `Classical.choice`, `Quot.sound`), and neither library declares an axiom of its own;
- a `sorry` would add `sorryAx`, and a `native_decide` would add `Lean.ofReduceBool`, so neither
  can enter a proof without changing a record.

A new theorem needs its record: `tests/test_tools/test_lean_proofs.py` refuses a theorem or
axiom of either library that `Axioms.lean` does not name.

## Checks against the package

`tests/test_tools/test_lean_proofs.py` also runs the Python functions against the proved
statements: `saturate` over every value near the range of every width from 1 to 12 bits,
`shift_round` over every value from -300 to 300 for shifts of 1 to 6 bits, and `sc_multiply`,
`sc_mux` and `sc_popcount` over seeded random 32-bit words.
