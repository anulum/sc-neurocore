/-
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — the axioms each proof rests on, fixed at build time.
-/

import SCNeuroCore.Saturate
import SCNeuroCore.ShiftRound
import SCNeuroCore.Bitstream
import safety_bounds

/-!
# Axiom record

Each `#guard_msgs` block fails the build unless `#print axioms` reports exactly the recorded
axioms for that theorem. Every theorem of both libraries, the `SCNeuroCore` proofs and the
safety bounds of `src/sc_neurocore/formal/proofs/safety_bounds.lean`, rests only on Lean's
standard axioms (`propext`, `Classical.choice`, `Quot.sound`), and neither library declares an
axiom of its own. A `sorry` would add `sorryAx` and a `native_decide` would add
`Lean.ofReduceBool`, so either change breaks the build.
-/

/-- info: 'SCNeuroCore.Bitstream.ones_le_length' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Bitstream.ones_le_length

/-- info: 'SCNeuroCore.Bitstream.ones_and_le_left' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Bitstream.ones_and_le_left

/-- info: 'SCNeuroCore.Bitstream.ones_and_le_right' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Bitstream.ones_and_le_right

/-- info: 'SCNeuroCore.Bitstream.ones_and_ge' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Bitstream.ones_and_ge

/-- info: 'SCNeuroCore.Bitstream.ones_and_frechet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Bitstream.ones_and_frechet

/-- info: 'SCNeuroCore.Bitstream.ones_mux' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Bitstream.ones_mux

/-- info: 'SCNeuroCore.Saturate.high_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Saturate.high_nonneg

/-- info: 'SCNeuroCore.Saturate.low_le_saturate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Saturate.low_le_saturate

/-- info: 'SCNeuroCore.Saturate.saturate_le_high' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Saturate.saturate_le_high

/-- info: 'SCNeuroCore.Saturate.saturate_of_mem' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Saturate.saturate_of_mem

/-- info: 'SCNeuroCore.Saturate.saturate_saturate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Saturate.saturate_saturate

/-- info: 'SCNeuroCore.Saturate.saturate_mono' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.Saturate.saturate_mono

/-- info: 'SCNeuroCore.Saturate.q8_8_range' does not depend on any axioms -/
#guard_msgs in
#print axioms SCNeuroCore.Saturate.q8_8_range

/-- info: 'SCNeuroCore.ShiftRound.roundShiftRight_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.ShiftRound.roundShiftRight_error

/-- info: 'SCNeuroCore.ShiftRound.roundShiftRight_multiple' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms SCNeuroCore.ShiftRound.roundShiftRight_multiple

/-- info: 'halt_triggered_complete' depends on axioms: [propext] -/
#guard_msgs in
#print axioms halt_triggered_complete

/-- info: 'monitor_soundness' depends on axioms: [propext] -/
#guard_msgs in
#print axioms monitor_soundness

/-- info: 'safe_of_halt_false' depends on axioms: [propext] -/
#guard_msgs in
#print axioms safe_of_halt_false

/-- info: 'halt_false_of_safe' depends on axioms: [propext] -/
#guard_msgs in
#print axioms halt_false_of_safe

/-- info: 'unsafe_of_halt_true' depends on axioms: [propext] -/
#guard_msgs in
#print axioms unsafe_of_halt_true

/-- info: 'halt_true_of_unsafe' depends on axioms: [propext] -/
#guard_msgs in
#print axioms halt_true_of_unsafe

/-- info: 'safe_transition' does not depend on any axioms -/
#guard_msgs in
#print axioms safe_transition

/-- info: 'safe_transition_halt_deasserted' depends on axioms: [propext] -/
#guard_msgs in
#print axioms safe_transition_halt_deasserted

/-- info: 'sc_precision_numerator_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sc_precision_numerator_bound

/-- info: 'sc_add_preserves_range' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sc_add_preserves_range

/-- info: 'lif_spike_resets' depends on axioms: [propext] -/
#guard_msgs in
#print axioms lif_spike_resets

/-- info: 'lif_integrate_clips' depends on axioms: [propext] -/
#guard_msgs in
#print axioms lif_integrate_clips

/-- info: 'lif_spike_branch_bounded' depends on axioms: [propext] -/
#guard_msgs in
#print axioms lif_spike_branch_bounded

/-- info: 'lif_integrate_branch_bounded' depends on axioms: [propext] -/
#guard_msgs in
#print axioms lif_integrate_branch_bounded

/-- info: 'lif_threshold_preserved' does not depend on any axioms -/
#guard_msgs in
#print axioms lif_threshold_preserved

/-- info: 'lif_v_max_preserved' does not depend on any axioms -/
#guard_msgs in
#print axioms lif_v_max_preserved

/-- info: 'lif_v_reset_preserved' does not depend on any axioms -/
#guard_msgs in
#print axioms lif_v_reset_preserved

/-- info: 'lif_reset_bound_preserved' does not depend on any axioms -/
#guard_msgs in
#print axioms lif_reset_bound_preserved

/-- info: 'lif_membrane_bounded' depends on axioms: [propext] -/
#guard_msgs in
#print axioms lif_membrane_bounded

/-- info: 'lif_next_membrane_bounded' depends on axioms: [propext] -/
#guard_msgs in
#print axioms lif_next_membrane_bounded

/-- info: 'scc_bounded' does not depend on any axioms -/
#guard_msgs in
#print axioms scc_bounded

/-- info: 'scc_left_bounded' does not depend on any axioms -/
#guard_msgs in
#print axioms scc_left_bounded

/-- info: 'scc_right_bounded' does not depend on any axioms -/
#guard_msgs in
#print axioms scc_right_bounded
