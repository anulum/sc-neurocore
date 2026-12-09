// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — bit-precise properties of the core engine's SC arithmetic
//! Properties of the scalar and packed SC operations of the C-FFI surface.
//!
//! Each property is an ordinary function returning whether it holds. `cargo test`
//! runs it on fixed and pseudo-random inputs, and the `kani` harnesses prove it
//! for every input: every pair or triple of `u32` words, and every packed array
//! of up to three `u64` words, with the output aliased to an input or not.

use crate::{
    sc_and_packed, sc_multiply, sc_mux, sc_mux_packed, sc_popcount, sc_popcount_packed,
    sc_saturating_sub,
};

/// The longest packed array the packed properties take.
pub(crate) const MAX_WORDS: usize = 3;

/// The count of an AND product lies within the Fréchet bounds of its inputs.
pub(crate) fn and_count_within_frechet_bounds(a: u32, b: u32) -> bool {
    let (ones_a, ones_b) = (sc_popcount(a), sc_popcount(b));
    let product = sc_popcount(sc_multiply(a, b));
    product <= ones_a.min(ones_b) && ones_a + ones_b <= 32 + product
}

/// A multiplexed word counts the ones of `a` under `sel` and of `b` outside it.
pub(crate) fn mux_count_decomposes(a: u32, b: u32, sel: u32) -> bool {
    sc_popcount(sc_mux(a, b, sel)) == sc_popcount(a & sel) + sc_popcount(b & !sel)
}

/// Saturating subtraction removes exactly the ones the two words share.
pub(crate) fn saturating_sub_removes_the_shared_ones(a: u32, b: u32) -> bool {
    sc_popcount(sc_saturating_sub(a, b)) == sc_popcount(a) - sc_popcount(sc_multiply(a, b))
}

/// The packed AND writes each word's AND into the first `words` words, also in place.
pub(crate) fn packed_and_writes_each_word(
    a: [u64; MAX_WORDS],
    b: [u64; MAX_WORDS],
    words: usize,
    in_place: bool,
) -> bool {
    let words = words.min(MAX_WORDS);
    let mut out = if in_place { a } else { [0u64; MAX_WORDS] };
    let out_ptr = out.as_mut_ptr();
    let a_ptr = if in_place {
        out_ptr.cast_const()
    } else {
        a.as_ptr()
    };
    // SAFETY: every pointer is valid and aligned for MAX_WORDS >= words elements, and
    // the in-place pointers come from one mutable borrow, which the contract allows.
    unsafe { sc_and_packed(a_ptr, b.as_ptr(), out_ptr, words) };
    (0..MAX_WORDS).all(|i| {
        let untouched = if in_place { a[i] } else { 0 };
        out[i] == if i < words { a[i] & b[i] } else { untouched }
    })
}

/// The packed MUX writes each word's selection into the first `words` words, also in place.
pub(crate) fn packed_mux_writes_each_word(
    a: [u64; MAX_WORDS],
    b: [u64; MAX_WORDS],
    sel: [u64; MAX_WORDS],
    words: usize,
    in_place: bool,
) -> bool {
    let words = words.min(MAX_WORDS);
    let mut out = if in_place { a } else { [0u64; MAX_WORDS] };
    let out_ptr = out.as_mut_ptr();
    let a_ptr = if in_place {
        out_ptr.cast_const()
    } else {
        a.as_ptr()
    };
    // SAFETY: as for the packed AND; the in-place pointers share one mutable borrow.
    unsafe { sc_mux_packed(a_ptr, b.as_ptr(), sel.as_ptr(), out_ptr, words) };
    (0..MAX_WORDS).all(|i| {
        let untouched = if in_place { a[i] } else { 0 };
        out[i]
            == if i < words {
                (a[i] & sel[i]) | (b[i] & !sel[i])
            } else {
                untouched
            }
    })
}

/// The packed population count is the sum of the first `words` words' counts.
pub(crate) fn packed_popcount_sums_the_words(data: [u64; MAX_WORDS], words: usize) -> bool {
    let words = words.min(MAX_WORDS);
    // SAFETY: `data` is valid and aligned for MAX_WORDS >= words elements.
    let total = unsafe { sc_popcount_packed(data.as_ptr(), words) };
    total
        == data[..words]
            .iter()
            .map(|w| u64::from(w.count_ones()))
            .sum::<u64>()
}

#[cfg(kani)]
mod harnesses {
    use super::*;

    #[kani::proof]
    fn sc_multiply_count_stays_within_the_frechet_bounds() {
        assert!(and_count_within_frechet_bounds(kani::any(), kani::any()));
    }

    #[kani::proof]
    fn sc_mux_count_is_the_selected_ones_of_each_input() {
        assert!(mux_count_decomposes(kani::any(), kani::any(), kani::any()));
    }

    #[kani::proof]
    fn sc_saturating_sub_removes_the_shared_ones() {
        assert!(saturating_sub_removes_the_shared_ones(
            kani::any(),
            kani::any()
        ));
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn sc_and_packed_writes_each_word_and_nothing_else() {
        assert!(packed_and_writes_each_word(
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any()
        ));
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn sc_mux_packed_writes_each_word_and_nothing_else() {
        assert!(packed_mux_writes_each_word(
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any()
        ));
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn sc_popcount_packed_is_the_sum_of_the_word_counts() {
        assert!(packed_popcount_sums_the_words(kani::any(), kani::any()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed xorshift sequence, so the sampled inputs are the same on every run.
    fn words(seed: u64, count: usize) -> Vec<u64> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            })
            .collect()
    }

    #[test]
    fn scalar_properties_hold_on_edges_and_samples() {
        let mut values: Vec<u32> = vec![0, 1, u32::MAX, 0x8000_0000, 0x5555_5555, 0xAAAA_AAAA];
        values.extend(
            words(0x9E37_79B9_7F4A_7C15, 64)
                .into_iter()
                .map(|w| w as u32),
        );
        for &a in &values {
            for &b in &values {
                assert!(and_count_within_frechet_bounds(a, b));
                assert!(saturating_sub_removes_the_shared_ones(a, b));
                for &sel in &values[..8] {
                    assert!(mux_count_decomposes(a, b, sel));
                }
            }
        }
    }

    #[test]
    fn packed_properties_hold_for_every_length_and_both_aliasings() {
        let sample = words(0xD1B5_4A32_D192_ED03, 9 * 16);
        let (chunks, _) = sample.as_chunks::<9>();
        for chunk in chunks {
            let a = [chunk[0], chunk[1], chunk[2]];
            let b = [chunk[3], chunk[4], chunk[5]];
            let sel = [chunk[6], chunk[7], chunk[8]];
            for words in 0..=MAX_WORDS + 1 {
                for in_place in [false, true] {
                    assert!(packed_and_writes_each_word(a, b, words, in_place));
                    assert!(packed_mux_writes_each_word(a, b, sel, words, in_place));
                }
                assert!(packed_popcount_sums_the_words(a, words));
            }
        }
    }
}
