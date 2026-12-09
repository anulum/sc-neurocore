/-
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — rounding error of the compiled right shift.
-/

namespace SCNeuroCore.ShiftRound

/-!
# Rounded right shift

For a negative shift, `sc_neurocore.compiler.function_units.shift_round(value, shift)`
returns `(value + (1 << (s - 1))) >> s` with `s = -shift`. Python's `>>` on integers is a
floor division by `2^s`, and so is Lean's `Int` division by a positive divisor. This module
states the shift for `s = k + 1` and proves that the shifted value, scaled back by `2^s`,
differs from the input by at most half a step, `2^k`, and by more than minus half a step:
the shift rounds to the nearest step, with ties rounded up. The proof covers the integer
function only.
-/

/-- `function_units.shift_round` for the right shift by `k + 1` bits. -/
def roundShiftRight (value : Int) (k : Nat) : Int := (value + 2 ^ k) / 2 ^ (k + 1)

/-- Scaled back by the step, the rounded value lies in `(value - 2^k, value + 2^k]`. -/
theorem roundShiftRight_error (value : Int) (k : Nat) :
    value - 2 ^ k < roundShiftRight value k * 2 ^ (k + 1) ∧
      roundShiftRight value k * 2 ^ (k + 1) ≤ value + 2 ^ k := by
  have hstep : (2 : Int) ^ (k + 1) = 2 ^ k * 2 := Int.pow_succ 2 k
  have hhalf : (0 : Int) < 2 ^ k := Int.pow_pos (by decide)
  have hpos : (0 : Int) < 2 ^ (k + 1) := by omega
  have hsplit := Int.ediv_mul_add_emod (value + 2 ^ k) (2 ^ (k + 1))
  have hrem_lo := Int.emod_nonneg (value + 2 ^ k) (Int.ne_of_gt hpos)
  have hrem_hi := Int.emod_lt_of_pos (value + 2 ^ k) hpos
  unfold roundShiftRight
  generalize (value + 2 ^ k) / 2 ^ (k + 1) * 2 ^ (k + 1) = scaled at *
  generalize (value + 2 ^ k) % 2 ^ (k + 1) = rem at *
  generalize (2 : Int) ^ (k + 1) = step at *
  generalize (2 : Int) ^ k = half at *
  omega

/-- A multiple of the step is shifted exactly. -/
theorem roundShiftRight_multiple (m : Int) (k : Nat) :
    roundShiftRight (m * 2 ^ (k + 1)) k = m := by
  have hpos : (0 : Int) < 2 ^ (k + 1) := Int.pow_pos (by decide)
  have hhalf : (0 : Int) < 2 ^ k := Int.pow_pos (by decide)
  have hstep : (2 : Int) ^ (k + 1) = 2 ^ k * 2 := Int.pow_succ 2 k
  have herr := roundShiftRight_error (m * 2 ^ (k + 1)) k
  have hlo : (m - 1) * 2 ^ (k + 1) < roundShiftRight (m * 2 ^ (k + 1)) k * 2 ^ (k + 1) := by
    rw [Int.sub_mul, Int.one_mul]
    omega
  have hhi : roundShiftRight (m * 2 ^ (k + 1)) k * 2 ^ (k + 1) < (m + 1) * 2 ^ (k + 1) := by
    rw [Int.add_mul, Int.one_mul]
    omega
  have h1 := Int.lt_of_mul_lt_mul_right hlo (Int.le_of_lt hpos)
  have h2 := Int.lt_of_mul_lt_mul_right hhi (Int.le_of_lt hpos)
  omega

end SCNeuroCore.ShiftRound
