<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`NUPACKInterface.validate_design` and `BitstreamToDNA.validate` now populate `cross_hybridization` with
non-interacting strand pairs sharing an antiparallel Watson-Crick complementary run of at least 8 `ACGT` bases
(excluding pairs within the same `DNAGate`, which are intended to bind; non-`ACGT` symbols never match) and mark
the report `valid: False` when any such pair is found. Before, `cross_hybridization` was always empty and a design
with complementary non-interacting strands reported `valid: True`. This is a sequence-length heuristic rather than a
thermodynamic ΔG° or homodimer/mismatch check. Optional `nupack` dispatch is exercised only through an
owner-authorised child-process stand-in wiring test (not an installed NUPACK 4 run). Verification scope: an internal
test-evidence review checked the stand-in test scope prior to the wording repair (test evidence only, not design);
the cross-hybridisation repair, stand-in wording repair, and design assessment against the cited primary sources were
performed by the author of the change under the owner's decision of 30 December 2026 (author self-assessment, not an
independent review; no independent biological or molecular design review has been performed).
