<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`formal/lean/` is a Lake project with Lean 4.36.0, and the `lean-proofs` job of `ci.yml` builds it with
warnings refused and re-checks every declaration with the bundled `leanchecker`; the build gate requires the
job. `SCNeuroCore.Saturate` proves that `compiler.function_units.saturate` stays in the signed range of its
width, keeps an in-range value, is idempotent and preserves order; `SCNeuroCore.ShiftRound` proves that the
rounded right shift of `shift_round` errs by at most half a step and shifts multiples exactly;
`SCNeuroCore.Bitstream` proves that a stream's count never exceeds its length, that the count of an AND
product lies within the Fréchet bounds whatever the correlation, and that a multiplexed stream counts the
selected ones of each input. The same build now compiles `src/sc_neurocore/formal/proofs/safety_bounds.lean`,
which until now only `FormalProofEngine` checked where Lean was installed. `SCNeuroCore/Axioms.lean` records
the axioms of every theorem and fails the build on any change, so a `sorry` cannot pass; every theorem rests
only on Lean's standard axioms. `docs/formal/lean_proofs.md` states what each proof covers, and
`tests/test_tools/test_lean_proofs.py` checks the project, the job and the axiom record, and runs the Python
functions against the proved statements.
