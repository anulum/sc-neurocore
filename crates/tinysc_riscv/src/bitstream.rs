// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — tinySC Bitstream Primitives (no_std)

//! Packed bitstream operations for bare-metal SC.
//!
//! Uses `u32` words (MCU-native) instead of `u64` to minimise register
//! pressure on RV32. All operations are `#[inline]` to enable the
//! compiler to vectorise on RV64+RVV targets.

/// Population count of a single u32 word.
///
/// On RISC-V, `custom-popcount` requires the board to implement the operand
/// and result registers at 0x800 and 0x801. All other builds use `count_ones`.
#[inline(always)]
pub fn popcount32(word: u32) -> u32 {
    #[cfg(all(
        feature = "custom-popcount",
        any(target_arch = "riscv32", target_arch = "riscv64")
    ))]
    {
        // Custom CSR-mapped popcount: write operand to CSR 0x800, read
        // result from CSR 0x801. Platform integrators bind these CSRs to silicon.
        // SAFETY: the feature is for boards that implement both registers. The two instructions touch
        // no memory and no stack, and only the register that is named as output.
        unsafe {
            let result: u32;
            core::arch::asm!(
                "csrw 0x800, {src}",
                "csrr {dst}, 0x801",
                src = in(reg) word,
                dst = out(reg) result,
            );
            result
        }
    }
    #[cfg(not(all(
        feature = "custom-popcount",
        any(target_arch = "riscv32", target_arch = "riscv64")
    )))]
    {
        word.count_ones()
    }
}

/// SC multiply (bitwise AND).
#[inline(always)]
pub fn sc_and(a: u32, b: u32) -> u32 {
    a & b
}

/// SC MUX (scaled addition): `(a & sel) | (b & !sel)`.
#[inline(always)]
pub fn sc_mux(a: u32, b: u32, sel: u32) -> u32 {
    (a & sel) | (b & !sel)
}

/// SC saturating subtraction: `a & !b`.
#[inline(always)]
pub fn sc_sub(a: u32, b: u32) -> u32 {
    a & !b
}

/// SC XOR (HDC bind).
#[inline(always)]
pub fn sc_xor(a: u32, b: u32) -> u32 {
    a ^ b
}

/// Popcount over a packed word slice.
#[inline]
pub fn popcount_slice(words: &[u32]) -> u32 {
    let mut total: u32 = 0;
    for &w in words {
        total = total.wrapping_add(popcount32(w));
    }
    total
}

/// SC AND over two packed word slices into `out`.
///
/// # Panics
/// Panics if slice lengths differ.
#[inline]
pub fn and_packed(a: &[u32], b: &[u32], out: &mut [u32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    let n = a.len();
    let mut i = 0;

    // Process 4 words at a time for better ILP
    while i + 4 <= n {
        out[i] = a[i] & b[i];
        out[i + 1] = a[i + 1] & b[i + 1];
        out[i + 2] = a[i + 2] & b[i + 2];
        out[i + 3] = a[i + 3] & b[i + 3];
        i += 4;
    }
    while i < n {
        out[i] = a[i] & b[i];
        i += 1;
    }
}

/// SC MUX over two packed word slices with a select bitstream.
///
/// # Panics
/// Panics if slice lengths differ.
#[inline]
pub fn mux_packed(a: &[u32], b: &[u32], sel: &[u32], out: &mut [u32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), sel.len());
    assert_eq!(a.len(), out.len());
    for i in 0..a.len() {
        out[i] = (a[i] & sel[i]) | (b[i] & !sel[i]);
    }
}

/// Return the complete logical words and the masked partial word.
#[inline]
fn logical_words(words: &[u32], bit_length: u32) -> (&[u32], u32) {
    assert!(bit_length.div_ceil(32) as usize <= words.len());
    let (prefix, tail) = words.split_at((bit_length / 32) as usize);
    let remaining = bit_length % 32;
    let partial = if remaining == 0 {
        0
    } else {
        tail[0] & ((1 << remaining) - 1)
    };
    (prefix, partial)
}

/// Estimated probability from a packed bitstream.
///
/// `bit_length` is the logical length (may be < `words.len() * 32`).
///
/// # Panics
/// Panics if the logical length exceeds the packed slice capacity.
pub fn probability(words: &[u32], bit_length: u32) -> f32 {
    if bit_length == 0 {
        return 0.0;
    }
    let (full, partial) = logical_words(words, bit_length);
    (popcount_slice(full) + popcount32(partial)) as f32 / bit_length as f32
}

/// SCC that the counted ones of two streams of `length` bits give (Alaghi & Hayes, 2013).
///
/// Both parts of the fraction are taken times the squared length, so they are
/// whole numbers of at most 64 bits and rare events keep their correlation.
/// Returns 0.0 when the streams share exactly as many ones as independent ones
/// would; that includes streams of equal bits.
fn correlation_from_counts(ones_a: u32, ones_b: u32, ones_in_both: u32, length: u32) -> f32 {
    let independent = u64::from(ones_a) * u64::from(ones_b);
    let observed = u64::from(ones_in_both) * u64::from(length);
    if observed > independent {
        let most = u64::from(ones_a.min(ones_b)) * u64::from(length);
        (observed - independent) as f32 / (most - independent) as f32
    } else if observed < independent {
        let shared = (u64::from(ones_a) + u64::from(ones_b)).saturating_sub(u64::from(length));
        let least = shared * u64::from(length);
        -((independent - observed) as f32 / (independent - least) as f32)
    } else {
        0.0
    }
}

/// SCC between two packed u32 bitstreams (Alaghi & Hayes, 2013).
///
/// # Panics
/// Panics if the slices differ in length or cannot hold the logical bits.
pub fn scc(a: &[u32], b: &[u32], bit_length: u32) -> f32 {
    assert_eq!(a.len(), b.len());
    if bit_length == 0 {
        return 0.0;
    }
    let (a, tail_a) = logical_words(a, bit_length);
    let (b, tail_b) = logical_words(b, bit_length);
    let and_count = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| popcount32(x & y))
        .sum::<u32>()
        + popcount32(tail_a & tail_b);
    correlation_from_counts(
        popcount_slice(a) + popcount32(tail_a),
        popcount_slice(b) + popcount32(tail_b),
        and_count,
        bit_length,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exercise the portable path even when a board feature is selected on the host.
    #[cfg(all(
        feature = "custom-popcount",
        not(any(target_arch = "riscv32", target_arch = "riscv64"))
    ))]
    #[test]
    fn custom_popcount_on_host_counts_every_bit_position() {
        for bit in 0..32 {
            let word = 1u32 << bit;
            assert_eq!(popcount32(word), 1);
            assert_eq!(popcount32(!word), 31);
        }
    }

    #[test]
    fn test_popcount32() {
        assert_eq!(popcount32(0), 0);
        assert_eq!(popcount32(u32::MAX), 32);
        assert_eq!(popcount32(0xAAAA_AAAA), 16);
    }

    #[test]
    fn test_sc_and() {
        assert_eq!(sc_and(0b1010, 0b1100), 0b1000);
    }

    #[test]
    fn test_sc_mux() {
        assert_eq!(sc_mux(0xFF, 0x00, 0x0F), 0x0F);
    }

    #[test]
    fn test_sc_sub() {
        assert_eq!(sc_sub(0b1110, 0b0110), 0b1000);
    }

    #[test]
    fn test_popcount_slice() {
        let words = [u32::MAX, u32::MAX];
        assert_eq!(popcount_slice(&words), 64);
    }

    #[test]
    fn test_and_packed() {
        let a = [0xAAAA_AAAAu32, 0xFFFF_FFFF];
        let b = [0x5555_5555u32, 0x0000_FFFF];
        let mut out = [0u32; 2];
        and_packed(&a, &b, &mut out);
        assert_eq!(out[0], 0);
        assert_eq!(out[1], 0x0000_FFFF);
    }

    #[test]
    fn test_mux_packed() {
        let a = [0xFFFF_FFFFu32];
        let b = [0x0000_0000u32];
        let s = [0x0000_FFFFu32];
        let mut out = [0u32; 1];
        mux_packed(&a, &b, &s, &mut out);
        assert_eq!(out[0], 0x0000_FFFF);
    }

    #[test]
    fn test_probability() {
        let words = [0xFFFF_FFFFu32]; // 32 ones
        assert!((probability(&words, 32) - 1.0).abs() < 1e-6);
        let words2 = [0u32];
        assert!((probability(&words2, 32) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_probability_masks_padding() {
        assert_eq!(probability(&[u32::MAX], 8), 1.0);
        assert_eq!(probability(&[0, u32::MAX, u32::MAX], 33), 1.0 / 33.0);
    }

    #[test]
    #[should_panic]
    fn test_probability_refuses_short_storage() {
        let _ = probability(&[u32::MAX], 33);
    }

    #[test]
    fn test_scc_ignores_padding_in_each_word_slice() {
        assert_eq!(scc(&[0x5], &[0xFFFF_FFFA], 4), -1.0);
    }

    #[test]
    fn test_scc_keeps_rare_events() {
        // One event in each stream of 4,096 bits, at different places, is full avoidance.
        let (mut first, mut second) = ([0u32; 128], [0u32; 128]);
        first[0] = 1;
        second[127] = 1 << 31;
        assert_eq!(scc(&first, &second, 4096), -1.0);
        assert_eq!(scc(&first, &first, 4096), 1.0);
        let silent = |words: [u32; 128]| words.map(|word| !word);
        assert_eq!(scc(&silent(first), &silent(second), 4096), -1.0);
    }

    #[test]
    fn test_scc_follows_the_counted_shares() {
        // 16 and 12 of 32 bits: 8 in common are 1/16 above their product, of 3/16 at most.
        assert_eq!(scc(&[0x0000_FFFF], &[0x000F_FF00], 32), 1.0 / 3.0);
        assert_eq!(scc(&[0x0000_FFFF], &[0x00FF_F000], 32), -1.0 / 3.0);
        assert_eq!(scc(&[0x0000_FFFF], &[0x00FF_00FF], 32), 0.0);
        assert_eq!(scc(&[0], &[0], 0), 0.0);
    }

    #[test]
    fn test_scc_identical() {
        let a = [0xAAAA_AAAAu32];
        let corr = scc(&a, &a, 32);
        assert!((corr - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_scc_anticorrelated() {
        let a = [0xAAAA_AAAAu32];
        let b = [0x5555_5555u32];
        let corr = scc(&a, &b, 32);
        assert!((corr - (-1.0)).abs() < 0.01);
    }
}
