// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Hardware fault injection for robustness testing

//! Public fault and ordinal-entropy numerical boundary regressions.

use sc_neurocore_engine::analysis::variability::permutation_entropy;
use sc_neurocore_engine::fault::*;

#[test]
fn nonfinite_byte_fault_parameters_leave_stream_unchanged() {
    type ByteFaultInjector = fn(&mut [u8], f64, u64) -> u64;
    let injectors: [ByteFaultInjector; 5] = [
        inject_bitflip_u8,
        inject_stuck_at_0_u8,
        inject_stuck_at_1_u8,
        inject_dropout_u8,
        inject_gaussian_u8,
    ];
    for rate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0] {
        for inject in injectors {
            let original = vec![0, 1, 1, 0, 0, 1];
            let mut data = original.clone();
            assert_eq!(inject(&mut data, rate, 42), 0);
            assert_eq!(data, original);
        }
    }
}

#[test]
fn nonfinite_packed_fault_rates_leave_words_unchanged() {
    for rate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0] {
        let initial = vec![0x5555_5555_5555_5555, 0xaaaa_aaaa_aaaa_aaaa];
        let mut data = initial.clone();
        inject_bitflips(&mut data, rate, 17);
        assert_eq!(data, initial);
        inject_stuck_at(&mut data, rate, true, 17);
        assert_eq!(data, initial);
        inject_stuck_at(&mut data, rate, false, 17);
        assert_eq!(data, initial);
    }
}

#[test]
fn entropy_invalid_order_delay_and_overflowing_span_are_nan() {
    for (order, delay) in [(0, 1), (2, 0), (usize::MAX, 2), (2, usize::MAX)] {
        assert!(permutation_entropy(&[0, 1, 0, 1], order, delay).is_nan());
    }
    assert!(permutation_entropy(&[], 2, 1).is_nan());
}

#[test]
fn entropy_needs_order_times_delay_steps() {
    assert!(permutation_entropy(&[4, 7, 1, 9, 6], 3, 2).is_nan());
    // 4 1 6 and 7 9 8 are two patterns: one bit of log2(3!).
    let actual = permutation_entropy(&[4, 7, 1, 9, 6, 8], 3, 2);
    assert!((actual - 1.0 / 6.0f64.log2()).abs() < 1e-14);
}

#[test]
fn entropy_of_single_samples_is_zero() {
    assert_eq!(permutation_entropy(&[0, 1, 0, 1], 1, 1), 0.0);
    assert_eq!(permutation_entropy(&[0, 1, 0, 1], 1, 4), 0.0);
    assert!(permutation_entropy(&[0, 1, 0, 1], 1, 5).is_nan());
}

#[test]
fn entropy_large_orders_match_independent_log_gamma_reference() {
    // Constants evaluated independently with libm lgamma, not the implementation's sum.
    for (order, expected) in [
        (16usize, 0.022_598_798_317_501_76_f64),
        (17usize, 0.020_687_827_519_360_75_f64),
        (32usize, 0.008_498_829_362_361_82_f64),
        (171usize, 0.000_973_911_534_257_754_5_f64),
    ] {
        let mut train: Vec<i32> = (0..order as i32).collect();
        train.push(-1);
        let actual = permutation_entropy(&train, order, 1);
        assert!(actual.is_finite() && actual > 0.0);
        assert!(
            (actual - expected).abs() < 1e-13,
            "order={order}: {actual} vs {expected}"
        );
    }
}

#[test]
fn entropy_does_not_merge_patterns_lost_by_word_encoding() {
    // With base64 encoding, positions >=11 vanish modulo2**64. These two
    // windows differ there but have identical lower-position ranks.
    let mut train: Vec<i32> = (0..64).collect();
    train.push(20);
    let expected = 0.0033784338036197017f64;
    assert!((permutation_entropy(&train, 64, 1) - expected).abs() < 1e-13);
}

#[test]
fn binary_ordinal_patterns_remain_distinct_at_large_orders() {
    for order in [16usize, 17, 32, 64, 171] {
        let mut train = vec![0i32; order + 1];
        train[order / 2] = 1;
        let expected = match order {
            16 => 0.022_598_798_317_501_76_f64,
            17 => 0.020_687_827_519_360_75_f64,
            32 => 0.008_498_829_362_361_82_f64,
            64 => 0.0033784338036197017f64,
            171 => 0.000_973_911_534_257_754_5_f64,
            _ => unreachable!(),
        };
        assert!((permutation_entropy(&train, order, 1) - expected).abs() < 1e-13);
    }
}

#[test]
fn finite_fault_draws_preserve_seeded_replay_and_saturating_rates() {
    let original = vec![0u8; 1000];
    let mut left = original.clone();
    let mut right = original.clone();
    let count = inject_gaussian_u8(&mut left, 0.8, 42);
    assert_eq!(count, inject_gaussian_u8(&mut right, 0.8, 42));
    assert_eq!(left, right);
    assert!(count > 0 && count < original.len() as u64);
    let mut word = [0u64];
    inject_bitflips(&mut word, 2.0, 1);
    assert_eq!(word, [u64::MAX]);
    let mut byte = [0u8];
    assert_eq!(inject_bitflip_u8(&mut byte, 2.0, 1), 1);
    assert_eq!(byte, [1]);
}

#[test]
fn entropy_ties_keep_original_position_order() {
    assert_eq!(permutation_entropy(&[0; 12], 3, 1), 0.0);
    let actual = permutation_entropy(&[0, 1, 0, 1, 0, 1], 3, 1);
    assert!((actual - 1.0 / 6.0f64.log2()).abs() < 1e-14);
}
