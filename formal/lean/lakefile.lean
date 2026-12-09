/-
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Lean build definition of the formal proofs.
-/

import Lake
open Lake DSL

package "SCNeuroCore"

@[default_target]
lean_lib SCNeuroCore

/-- The safety bounds the Python `FormalProofEngine` checks, built from their package file. -/
@[default_target]
lean_lib SafetyBounds where
  srcDir := "../../src/sc_neurocore/formal/proofs"
  roots := #[`safety_bounds]
