<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`FormalProofEngine.check_proofs` no longer accepts a theorem without a proof. Lean only warns of `sorry` and takes any
axiom, and the check looked for the word "error" alone, so a file with a proof left out, or with a private axiom that
proves everything, passed. It asks Lean now on which axioms each reviewed theorem rests and refuses every one outside
Lean's standard three. The proofs that this package ships pass the stricter check.
A refusal tells the reason; before, an error of Lean was reported without its text. `list_axioms` and `list_theorems`
also find private, indented and attributed declarations and skip comments. `check_proofs` takes a `timeout`.
