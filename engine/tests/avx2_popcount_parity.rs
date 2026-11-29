// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — avx2_popcount_parity.rs

//! Direct AVX2 parity, byte-accumulator boundaries and unequal operands.

#![cfg(target_arch = "x86_64")]

use sc_neurocore_engine::simd::avx2::{
    fused_and_popcount_avx2, fused_xor_popcount_avx2, popcount_avx2,
};

fn available() -> bool {
    let available = std::is_x86_feature_detected!("avx2");
    if !available {
        eprintln!("AVX2 is unavailable; direct vector assertions require the recorded AVX2 host.");
    }
    available
}

fn check(a: &[u64], b: &[u64]) {
    let expected: u64 = a.iter().map(|word| u64::from(word.count_ones())).sum();
    let and: u64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| u64::from((x & y).count_ones()))
        .sum();
    let xor: u64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| u64::from((x ^ y).count_ones()))
        .sum();
    // SAFETY: Every caller first detects AVX2; all input slices remain valid.
    unsafe {
        assert_eq!(popcount_avx2(a), expected, "count length {}", a.len());
        assert_eq!(
            fused_and_popcount_avx2(a, b),
            and,
            "AND lengths {},{}",
            a.len(),
            b.len()
        );
        assert_eq!(
            fused_xor_popcount_avx2(a, b),
            xor,
            "XOR lengths {},{}",
            a.len(),
            b.len()
        );
    }
}

#[test]
fn all_bits_and_flush_boundaries_match_scalar() {
    if !available() {
        return;
    }
    for length in [
        0, 1, 3, 4, 15, 16, 17, 31, 32, 63, 64, 123, 124, 125, 128, 247, 248, 249, 255, 256, 257,
        1024, 4097,
    ] {
        let ones = vec![u64::MAX; length];
        let zero = vec![0; length];
        check(&ones, &ones);
        check(&ones, &zero);
        check(&zero, &ones);
        check(&zero, &zero);
    }
}

#[test]
fn deterministic_words_and_unaligned_views_match_scalar() {
    if !available() {
        return;
    }
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut a = Vec::new();
    let mut b = Vec::new();
    for _ in 0..4100 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        a.push(state);
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        b.push(state);
    }
    for offset in 0..4 {
        for length in [
            0, 1, 3, 4, 15, 16, 17, 31, 32, 63, 64, 128, 255, 256, 257, 1024, 4097,
        ] {
            check(
                &a[offset..offset + length],
                &b[(3 - offset)..(3 - offset) + length],
            );
        }
    }
}

#[test]
fn mismatched_lengths_keep_the_common_prefix() {
    if !available() {
        return;
    }
    let a = vec![0xaaaa_aaaa_aaaa_aaaa; 1025];
    let b = vec![0x5555_5555_5555_5555; 1025];
    for (left, right) in [
        (0, 1025),
        (1025, 0),
        (1, 1025),
        (1025, 3),
        (16, 17),
        (257, 256),
        (1024, 1025),
    ] {
        check(&a[..left], &b[..right]);
    }
}
