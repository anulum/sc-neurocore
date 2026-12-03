// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — simd_portable_equivalence.rs

//! Portable-reference equivalence and atomic bounds checks across public SIMD kernels.

use std::panic::{catch_unwind, AssertUnwindSafe};

use sc_neurocore_engine::simd::{
    avx2, avx512, bernoulli_compare_batch_1024, dot_f64_dispatch, fused_and_popcount_dispatch,
    fused_xor_popcount_dispatch, hamming_distance_dispatch, max_f64_dispatch, neon, pack_dispatch,
    pack_dispatch_into, popcount_dispatch, rvv, scale_f64_dispatch, softmax_inplace_f64_dispatch,
    sum_f64_dispatch, sve,
};

fn ref_pack(bits: &[u8]) -> Vec<u64> {
    let mut out = vec![0_u64; bits.len().div_ceil(64)];
    for (idx, &byte) in bits.iter().enumerate() {
        if byte != 0 {
            out[idx / 64] |= 1_u64 << (idx % 64);
        }
    }
    out
}

fn ref_popcount(words: &[u64]) -> u64 {
    words.iter().map(|&w| u64::from(w.count_ones())).sum()
}

fn ref_fused_and_popcount(a: &[u64], b: &[u64]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| u64::from((x & y).count_ones()))
        .sum()
}

fn ref_fused_xor_popcount(a: &[u64], b: &[u64]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
        .sum()
}

fn ref_dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn ref_max_f64(a: &[f64]) -> f64 {
    a.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn ref_sum_f64(a: &[f64]) -> f64 {
    a.iter().sum()
}

fn ref_scale_f64(alpha: f64, y: &[f64]) -> Vec<f64> {
    y.iter().map(|&v| v * alpha).collect()
}

fn ref_softmax_f64(scores: &[f64]) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    let max_val = ref_max_f64(scores);
    let mut out: Vec<f64> = scores.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f64 = out.iter().sum();
    if sum > 0.0 {
        for v in &mut out {
            *v /= sum;
        }
    }
    out
}

fn ref_bernoulli_batch_1024(buf: &[u8], threshold: u8) -> [u64; 16] {
    let mut out = [0_u64; 16];
    for word_idx in 0..16 {
        let mut word = 0_u64;
        for bit in 0..64 {
            if buf[word_idx * 64 + bit] < threshold {
                word |= 1_u64 << bit;
            }
        }
        out[word_idx] = word;
    }
    out
}

fn det_words(count: usize, mut seed: u64) -> Vec<u64> {
    (0..count)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        })
        .collect()
}

fn det_bytes(count: usize, mut seed: u64) -> Vec<u8> {
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 56) as u8
        })
        .collect()
}

fn det_f64s(count: usize, mut seed: u64) -> Vec<f64> {
    (0..count)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let unit = (seed >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
            (unit - 0.5) * 20.0
        })
        .collect()
}

fn approx_eq(got: f64, expected: f64, tol: f64, ctx: &str) {
    if expected.is_infinite() {
        assert_eq!(got, expected, "{ctx}: expected {expected}, got {got}");
    } else {
        let scale = 1.0_f64.max(expected.abs());
        assert!(
            (got - expected).abs() <= tol * scale,
            "{ctx}: expected {expected}, got {got} (diff {})",
            (got - expected).abs()
        );
    }
}

#[test]
fn bit_ops_dispatch_and_backends_match_portable_reference() {
    let bytes = det_bytes(1100, 0xA1B2_C3D4_E5F6_0718);
    let words_a = det_words(300, 0x1122_3344_5566_7788);
    let words_b = det_words(300, 0x8877_6655_4433_2211);

    let bit_lengths = [
        0_usize, 1, 2, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1024, 1031,
    ];
    for offset in [0_usize, 1, 3, 7] {
        for len in bit_lengths {
            let slice = &bytes[offset..offset + len];
            let expected = ref_pack(slice);
            assert_eq!(
                pack_dispatch(slice).data,
                expected,
                "pack_dispatch len={len} off={offset}"
            );
            let mut into = vec![u64::MAX; len.div_ceil(64)];
            pack_dispatch_into(slice, &mut into).expect("matching output length succeeds");
            assert_eq!(into, expected, "pack_dispatch_into len={len} off={offset}");
            #[cfg(not(any(
                all(target_arch = "aarch64", target_feature = "sve"),
                all(target_arch = "riscv64", target_feature = "v")
            )))]
            // SAFETY: Portable SVE and RVV fallbacks have no target-feature requirements on non-SVE/RVV hosts.
            unsafe {
                assert_eq!(sve::pack_sve(slice), expected);
                assert_eq!(rvv::pack_rvv(slice), expected);
            }
        }
    }

    let word_lengths = [
        0_usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 63, 64, 65, 129, 257,
    ];
    for offset in [0_usize, 1, 2, 3] {
        for len in word_lengths {
            let a = &words_a[offset..offset + len];
            let b = &words_b[(3 - offset)..(3 - offset) + len];
            let exp_pop = ref_popcount(a);
            let exp_and = ref_fused_and_popcount(a, b);
            let exp_xor = ref_fused_xor_popcount(a, b);

            assert_eq!(
                popcount_dispatch(a),
                exp_pop,
                "popcount len={len} off={offset}"
            );
            assert_eq!(
                fused_and_popcount_dispatch(a, b),
                exp_and,
                "and len={len} off={offset}"
            );
            assert_eq!(
                fused_xor_popcount_dispatch(a, b),
                exp_xor,
                "xor len={len} off={offset}"
            );
            assert_eq!(
                hamming_distance_dispatch(a, b),
                exp_xor,
                "hamming len={len} off={offset}"
            );

            // SAFETY: Portable fallbacks on this target have no unguarded feature requirements.
            #[cfg(not(target_arch = "aarch64"))]
            unsafe {
                assert_eq!(neon::popcount_neon(a), exp_pop);
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "sve")))]
            // SAFETY: Portable SVE fallback has no target-feature requirements on non-SVE builds.
            unsafe {
                assert_eq!(sve::popcount_sve(a), exp_pop);
                assert_eq!(sve::fused_and_popcount_sve(a, b), exp_and);
                assert_eq!(sve::fused_xor_popcount_sve(a, b), exp_xor);
                assert_eq!(sve::hamming_distance_sve(a, b), exp_xor);
            }
            #[cfg(not(all(target_arch = "riscv64", target_feature = "v")))]
            // SAFETY: Portable RVV fallback has no target-feature requirements on non-RVV builds.
            unsafe {
                assert_eq!(rvv::popcount_rvv(a), exp_pop);
                assert_eq!(rvv::fused_and_popcount_rvv(a, b), exp_and);
                assert_eq!(rvv::fused_xor_popcount_rvv(a, b), exp_xor);
                assert_eq!(rvv::hamming_distance_rvv(a, b), exp_xor);
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 is verified by runtime CPU feature detection above.
                    unsafe {
                        assert_eq!(avx2::popcount_avx2(a), exp_pop);
                        assert_eq!(avx2::fused_and_popcount_avx2(a, b), exp_and);
                        assert_eq!(avx2::fused_xor_popcount_avx2(a, b), exp_xor);
                        assert_eq!(avx2::hamming_distance_avx2(a, b), exp_xor);
                    }
                }
                if std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512vpopcntdq")
                {
                    // SAFETY: AVX-512F and VPOPCNTDQ are verified by runtime detection above.
                    unsafe {
                        assert_eq!(avx512::popcount_avx512(a), exp_pop);
                        assert_eq!(avx512::fused_and_popcount_avx512(a, b), exp_and);
                        assert_eq!(avx512::fused_xor_popcount_avx512(a, b), exp_xor);
                    }
                }
            }
        }
    }
}

#[test]
fn f64_ops_dispatch_and_backends_match_portable_reference() {
    let data_a = det_f64s(300, 0xCAFE_BABE_1234_5678);
    let data_b = det_f64s(300, 0x0FED_CBA9_8765_4321);
    let lengths = [
        0_usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257,
    ];

    for offset in [0_usize, 1, 2, 3] {
        for len in lengths {
            let a = &data_a[offset..offset + len];
            let b = &data_b[(3 - offset)..(3 - offset) + len];
            let exp_dot = ref_dot_f64(a, b);
            let exp_max = ref_max_f64(a);
            let exp_sum = ref_sum_f64(a);
            let exp_scaled = ref_scale_f64(-2.25, a);
            let exp_soft = ref_softmax_f64(a);

            approx_eq(dot_f64_dispatch(a, b), exp_dot, 1e-11, "dot_dispatch");
            approx_eq(max_f64_dispatch(a), exp_max, 1e-12, "max_dispatch");
            approx_eq(sum_f64_dispatch(a), exp_sum, 1e-11, "sum_dispatch");

            let mut scaled = a.to_vec();
            scale_f64_dispatch(-2.25, &mut scaled);
            for (i, (&got, &exp)) in scaled.iter().zip(&exp_scaled).enumerate() {
                approx_eq(got, exp, 1e-12, &format!("scale_dispatch[{i}]"));
            }

            let mut soft = a.to_vec();
            softmax_inplace_f64_dispatch(&mut soft);
            for (i, (&got, &exp)) in soft.iter().zip(&exp_soft).enumerate() {
                approx_eq(got, exp, 1e-11, &format!("softmax_dispatch[{i}]"));
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx") {
                    // SAFETY: AVX is verified by runtime CPU feature detection above.
                    unsafe {
                        approx_eq(avx2::dot_f64_avx(a, b), exp_dot, 1e-11, "dot_avx");
                        approx_eq(avx2::max_f64_avx(a), exp_max, 1e-12, "max_avx");
                        approx_eq(avx2::sum_f64_avx(a), exp_sum, 1e-11, "sum_avx");
                        let mut s = a.to_vec();
                        avx2::scale_f64_avx(-2.25, &mut s);
                        for (&got, &exp) in s.iter().zip(&exp_scaled) {
                            approx_eq(got, exp, 1e-12, "scale_avx");
                        }
                    }
                }
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 is verified by runtime CPU feature detection above.
                    unsafe {
                        approx_eq(avx2::max_f64_avx2(a), exp_max, 1e-12, "max_avx2");
                        approx_eq(avx2::sum_f64_avx2(a), exp_sum, 1e-11, "sum_avx2");
                        let mut s = a.to_vec();
                        avx2::scale_f64_avx2(-2.25, &mut s);
                        for (&got, &exp) in s.iter().zip(&exp_scaled) {
                            approx_eq(got, exp, 1e-12, "scale_avx2");
                        }
                        let mut sm = a.to_vec();
                        avx2::softmax_inplace_f64_avx2(&mut sm);
                        for (&got, &exp) in sm.iter().zip(&exp_soft) {
                            approx_eq(got, exp, 1e-11, "softmax_avx2");
                        }
                    }
                    if std::is_x86_feature_detected!("fma") {
                        // SAFETY: Both AVX2 and FMA are verified by runtime detection above.
                        let got = unsafe { avx2::dot_f64_avx2(a, b) };
                        approx_eq(got, exp_dot, 1e-11, "dot_avx2");
                    }
                }
                if std::is_x86_feature_detected!("avx512f") {
                    // SAFETY: AVX-512F is verified by runtime CPU feature detection above.
                    unsafe {
                        approx_eq(avx512::dot_f64_avx512(a, b), exp_dot, 1e-11, "dot_avx512");
                        approx_eq(avx512::max_f64_avx512(a), exp_max, 1e-12, "max_avx512");
                        approx_eq(avx512::sum_f64_avx512(a), exp_sum, 1e-11, "sum_avx512");
                        let mut s = a.to_vec();
                        avx512::scale_f64_avx512(-2.25, &mut s);
                        for (&got, &exp) in s.iter().zip(&exp_scaled) {
                            approx_eq(got, exp, 1e-12, "scale_avx512");
                        }
                    }
                }
            }
        }
    }

    // Mismatched lengths use the common prefix.
    let short = &data_a[..5];
    let long = &data_b[..37];
    approx_eq(
        dot_f64_dispatch(short, long),
        ref_dot_f64(short, long),
        1e-11,
        "dot_mismatch_a",
    );
    approx_eq(
        dot_f64_dispatch(long, short),
        ref_dot_f64(long, short),
        1e-11,
        "dot_mismatch_b",
    );

    // Softmax numerical stability under extreme shifts.
    let mut shifted: Vec<f64> = (0..33).map(|i| 1.0e4 + i as f64 * 0.25).collect();
    let expected_shifted = ref_softmax_f64(&shifted);
    softmax_inplace_f64_dispatch(&mut shifted);
    assert!(shifted.iter().all(|v| v.is_finite() && *v >= 0.0));
    approx_eq(shifted.iter().sum(), 1.0, 1e-11, "softmax_shifted_sum");
    for (&got, &exp) in shifted.iter().zip(&expected_shifted) {
        approx_eq(got, exp, 1e-11, "softmax_shifted_elem");
    }
}

#[test]
fn bernoulli_batch_1024_matches_scalar_across_offsets_and_thresholds() {
    let raw = det_bytes(1040, 0xDEAD_BEEF_9988_7766);
    let thresholds = [0_u8, 1, 2, 63, 64, 127, 128, 129, 254, 255];

    for offset in [0_usize, 1, 3, 7, 15] {
        let buf = &raw[offset..offset + 1024];
        for threshold in thresholds {
            let expected = ref_bernoulli_batch_1024(buf, threshold);

            let mut got = [0xAA55_AA55_AA55_AA55_u64; 16];
            bernoulli_compare_batch_1024(buf, threshold, &mut got);
            assert_eq!(got, expected, "dispatch off={offset} thresh={threshold}");

            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    let mut got_avx2 = [0xAA55_AA55_AA55_AA55_u64; 16];
                    // SAFETY: AVX2 is verified by runtime detection; `buf.len() == 1024`, `out.len() == 16`.
                    unsafe { avx2::bernoulli_compare_batch_avx2(buf, threshold, &mut got_avx2) };
                    assert_eq!(got_avx2, expected, "avx2 off={offset} thresh={threshold}");
                }
                if std::is_x86_feature_detected!("avx512bw") {
                    let mut got_avx512 = [0xAA55_AA55_AA55_AA55_u64; 16];
                    // SAFETY: AVX-512BW is verified by runtime detection; `buf.len() == 1024`, `out.len() == 16`.
                    unsafe {
                        avx512::bernoulli_compare_batch_avx512(buf, threshold, &mut got_avx512);
                    }
                    assert_eq!(
                        got_avx512, expected,
                        "avx512 off={offset} thresh={threshold}"
                    );
                }
            }
        }
    }
}

#[test]
fn bernoulli_batch_short_inputs_fail_atomically_without_partial_mutation() {
    const SENTINEL: u64 = 0xDEAD_BEEF_CAFE_BABE;
    let short_buf = vec![0_u8; 128];
    let full_buf = vec![0_u8; 1024];

    // Dispatch with short buffer must panic without modifying any element of `out`.
    let mut out = [SENTINEL; 16];
    let res = catch_unwind(AssertUnwindSafe(|| {
        bernoulli_compare_batch_1024(&short_buf, 128, &mut out);
    }));
    assert!(res.is_err(), "short buf must panic");
    assert_eq!(
        out, [SENTINEL; 16],
        "short buf must not partially mutate out"
    );

    // Dispatch with short output must panic without modifying any element of `out`.
    let mut short_out = [SENTINEL; 4];
    let res = catch_unwind(AssertUnwindSafe(|| {
        bernoulli_compare_batch_1024(&full_buf, 128, &mut short_out);
    }));
    assert!(res.is_err(), "short out must panic");
    assert_eq!(
        short_out, [SENTINEL; 4],
        "short out must not partially mutate out"
    );

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let mut out_avx2 = [SENTINEL; 16];
            let r1 = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: AVX2 is verified by runtime detection; testing atomic length check.
                unsafe { avx2::bernoulli_compare_batch_avx2(&short_buf, 128, &mut out_avx2) };
            }));
            assert!(r1.is_err());
            assert_eq!(out_avx2, [SENTINEL; 16]);

            let mut short_out_avx2 = [SENTINEL; 4];
            let r2 = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: AVX2 is verified by runtime detection; testing atomic length check.
                unsafe { avx2::bernoulli_compare_batch_avx2(&full_buf, 128, &mut short_out_avx2) };
            }));
            assert!(r2.is_err());
            assert_eq!(short_out_avx2, [SENTINEL; 4]);
        }
        if std::is_x86_feature_detected!("avx512bw") {
            let mut out_avx512 = [SENTINEL; 16];
            let r1 = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: AVX-512BW is verified by runtime detection; testing atomic length check.
                unsafe {
                    avx512::bernoulli_compare_batch_avx512(&short_buf, 128, &mut out_avx512);
                }
            }));
            assert!(r1.is_err());
            assert_eq!(out_avx512, [SENTINEL; 16]);

            let mut short_out_avx512 = [SENTINEL; 4];
            let r2 = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: AVX-512BW is verified by runtime detection; testing atomic length check.
                unsafe {
                    avx512::bernoulli_compare_batch_avx512(&full_buf, 128, &mut short_out_avx512);
                }
            }));
            assert!(r2.is_err());
            assert_eq!(short_out_avx512, [SENTINEL; 4]);
        }
    }
}
