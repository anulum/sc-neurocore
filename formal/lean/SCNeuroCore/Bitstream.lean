/-
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — counting bounds of stochastic multiplication and selection.
-/

namespace SCNeuroCore.Bitstream

/-!
# Stochastic bitstream counts

A unipolar stochastic bitstream encodes the value `ones / length`. The core engine bridge
(`sc_neurocore._native.core_engine_bridge`) multiplies two streams with a bitwise AND
(`sc_multiply`), selects between two streams with a multiplexer (`sc_mux`) and counts ones
with `sc_popcount`. This module states those operations on lists of bits and proves:

* a count never exceeds the stream length, so a decoded value lies in `[0, 1]`;
* the count of an AND product lies within the Fréchet bounds
  `ones a + ones b - length ≤ ones (a AND b) ≤ min (ones a) (ones b)`, whatever the
  correlation of the inputs;
* the count of a multiplexed stream is exactly the count taken from the first input where the
  select bit is set plus the count taken from the second input where it is clear.

The proofs are about the counts of fixed bit sequences. They do not state the expected value
of a random stream, and they do not cover the 32-bit word packing of the engine.
-/

/-- The number of set bits of a stream (`sc_popcount`). -/
def ones : List Bool → Nat
  | [] => 0
  | bit :: rest => (if bit then 1 else 0) + ones rest

/-- The bitwise AND of two streams (`sc_multiply`). -/
def andStream (a b : List Bool) : List Bool := List.zipWith (· && ·) a b

/-- The multiplexer: the first input where `sel` is set, else the second (`sc_mux`). -/
def muxStream : List Bool → List Bool → List Bool → List Bool
  | s :: sel, x :: a, y :: b => (if s then x else y) :: muxStream sel a b
  | _, _, _ => []

/-- A count never exceeds the stream length. -/
theorem ones_le_length (bits : List Bool) : ones bits ≤ bits.length := by
  induction bits with
  | nil => simp [ones]
  | cons bit rest ih => cases bit <;> simp [ones] <;> omega

/-- An AND product has no more ones than its first input. -/
theorem ones_and_le_left (a b : List Bool) : ones (andStream a b) ≤ ones a := by
  induction a generalizing b with
  | nil => simp [andStream, ones]
  | cons x a ih =>
    cases b with
    | nil => simp [andStream, ones]
    | cons y b =>
      have h := ih b
      simp only [andStream, List.zipWith_cons_cons] at h ⊢
      cases x <;> cases y <;> simp [ones] <;> omega

/-- An AND product has no more ones than its second input. -/
theorem ones_and_le_right (a b : List Bool) : ones (andStream a b) ≤ ones b := by
  induction a generalizing b with
  | nil => simp [andStream, ones]
  | cons x a ih =>
    cases b with
    | nil => simp [andStream, ones]
    | cons y b =>
      have h := ih b
      simp only [andStream, List.zipWith_cons_cons] at h ⊢
      cases x <;> cases y <;> simp [ones] <;> omega

/-- For equal lengths, an AND product has at least `ones a + ones b - length` ones. -/
theorem ones_and_ge (a b : List Bool) (hlen : a.length = b.length) :
    ones a + ones b ≤ a.length + ones (andStream a b) := by
  induction a generalizing b with
  | nil =>
    cases b with
    | nil => simp [andStream, ones]
    | cons _ _ => simp at hlen
  | cons x a ih =>
    cases b with
    | nil => simp at hlen
    | cons y b =>
      have h := ih b (by simpa using hlen)
      simp only [andStream, List.zipWith_cons_cons, List.length_cons] at h ⊢
      cases x <;> cases y <;> simp [ones] <;> omega

/-- The Fréchet bounds of stochastic multiplication, in one statement. -/
theorem ones_and_frechet (a b : List Bool) (hlen : a.length = b.length) :
    ones a + ones b ≤ a.length + ones (andStream a b) ∧
      ones (andStream a b) ≤ min (ones a) (ones b) :=
  ⟨ones_and_ge a b hlen, Nat.le_min.mpr ⟨ones_and_le_left a b, ones_and_le_right a b⟩⟩

/-- For equal lengths, a multiplexed stream counts the ones of `a` where `sel` is set plus
the ones of `b` where `sel` is clear. -/
theorem ones_mux (sel a b : List Bool) (ha : sel.length = a.length) (hb : sel.length = b.length) :
    ones (muxStream sel a b) = ones (andStream sel a) + ones (andStream (sel.map not) b) := by
  induction sel generalizing a b with
  | nil => simp [muxStream, andStream, ones]
  | cons s sel ih =>
    cases a with
    | nil => simp at ha
    | cons x a =>
      cases b with
      | nil => simp at hb
      | cons y b =>
        have h := ih a b (by simpa using ha) (by simpa using hb)
        simp only [muxStream, andStream, List.zipWith_cons_cons, List.map_cons] at h ⊢
        cases s <;> cases x <;> cases y <;> simp [ones] <;> omega

end SCNeuroCore.Bitstream
