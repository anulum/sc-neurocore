<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_precision_numerator_bound` (`4·k·(N−k) ≤ N²`) and `sc_add_preserves_range` in
`src/sc_neurocore/formal/proofs/safety_bounds.lean` are theorems now, proved in core Lean without Mathlib,
so the file declares no axiom. `FormalProofEngine`'s reviewed axiom allowlist is empty and its theorem
inventory holds the 23 names; `SafetyMonitor` and `docs/api/formal.md` say that all six monitored properties
are proved. The page no longer cites `engine/tests/test_sc_precision.rs` and `engine/tests/test_sc_add.rs`
as cross-checks, because neither file exists, and `docs/api/evo_substrate.md` no longer names a Lean
theorem for the plasticity invariant, which no Lean statement covers.
