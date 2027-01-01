<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Every Rust crate outside the engine is checked with Clippy on the hosted runs, and all Go source with `gofmt` and
`go vet` (`tools/native_lint_check.py`). Only the engine and one tool were. Each unsafe block in these crates states why
it is sound, in the form that Clippy looks for; 49 did not.
