/-
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — signed saturation of the compiled function units.
-/

namespace SCNeuroCore.Saturate

/-!
# Signed saturation

`sc_neurocore.compiler.function_units.saturate(value, data_width)` clamps an integer to
the signed range of a `data_width`-bit word, `[-2^(w-1), 2^(w-1) - 1]`. This module states
that function over `Int` and proves that its result stays in the range, that it leaves an
in-range value unchanged, that applying it twice changes nothing, and that it preserves
order. The proofs cover the integer function only, not the Python arbitrary-precision
arithmetic that runs it or the generated hardware.
-/

/-- The largest code of a signed `w`-bit word, `2^(w-1) - 1`. -/
def high (w : Nat) : Int := ((2 ^ (w - 1) : Nat) : Int) - 1

/-- The smallest code of a signed `w`-bit word, `-2^(w-1)`. -/
def low (w : Nat) : Int := -high w - 1

/-- `function_units.saturate`: `max(-high - 1, min(high, value))`. -/
def saturate (value : Int) (w : Nat) : Int := max (low w) (min (high w) value)

/-- The largest code is not negative, so the range is never empty. -/
theorem high_nonneg (w : Nat) : 0 ≤ high w := by
  have h : 0 < 2 ^ (w - 1) := Nat.two_pow_pos (w - 1)
  unfold high
  omega

/-- Saturation never returns a value below the smallest code. -/
theorem low_le_saturate (value : Int) (w : Nat) : low w ≤ saturate value w := by
  unfold saturate
  omega

/-- Saturation never returns a value above the largest code. -/
theorem saturate_le_high (value : Int) (w : Nat) : saturate value w ≤ high w := by
  have h := high_nonneg w
  unfold saturate low
  omega

/-- A value already in the range is returned unchanged. -/
theorem saturate_of_mem (value : Int) (w : Nat) (hl : low w ≤ value) (hh : value ≤ high w) :
    saturate value w = value := by
  unfold saturate
  omega

/-- Saturating a saturated value changes nothing. -/
theorem saturate_saturate (value : Int) (w : Nat) :
    saturate (saturate value w) w = saturate value w :=
  saturate_of_mem _ w (low_le_saturate value w) (saturate_le_high value w)

/-- Saturation preserves order. -/
theorem saturate_mono (w : Nat) {a b : Int} (hab : a ≤ b) : saturate a w ≤ saturate b w := by
  unfold saturate
  omega

/-- The 16-bit range of the Q8.8 words is `[-32768, 32767]`. -/
theorem q8_8_range : low 16 = -32768 ∧ high 16 = 32767 := by
  decide

end SCNeuroCore.Saturate
