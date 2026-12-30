// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Hardware fault injection for robustness testing

//! Public packed-prefix and normalized byte-statistics regressions.

use stochastic_doctor_core::*;

#[test]
fn packed_precision_ignores_dirty_padding_and_excess_words() {
    let data = [0xffff_ffff_ffff_fff5, u64::MAX];
    let (probability, variance) = precision_packed(&data, 4);
    assert_eq!(probability, 0.5);
    assert_eq!(variance, 0.0625);
    assert_eq!(precision_packed(&[u64::MAX; 2], 4), (1.0, 0.0));
}

#[test]
fn packed_correlation_ignores_dirty_padding_and_extra_words() {
    let a = [0xffff_ffff_ffff_fff3, u64::MAX];
    let b = [0xffff_ffff_ffff_fff5, u64::MAX];
    assert_eq!(scc_packed(&a, &b, 4), 0.0);
    assert_eq!(scc_packed(&a, &a, 4), 1.0);
    assert_eq!(scc_packed(&a, &[3], 4), 1.0);
}

#[test]
fn rare_events_keep_their_correlation_in_long_streams() {
    // One event in each stream, at different places, is full avoidance.
    let length = 1_280_000;
    let (mut first, mut second) = (vec![0u8; length], vec![0u8; length]);
    first[0] = 1;
    second[length - 1] = 1;
    assert_eq!(scc_bytes(&first, &second), -1.0);
    assert_eq!(scc_bytes(&first, &first), 1.0);
    let (mut words_a, mut words_b) = (vec![0u64; length / 64], vec![0u64; length / 64]);
    words_a[0] = 1;
    words_b[length / 64 - 1] = 1 << 63;
    assert_eq!(scc_packed(&words_a, &words_b, length), -1.0);
    assert_eq!(scc_packed(&words_a, &words_a, length), 1.0);
    let silent = |words: &[u64]| words.iter().map(|word| !word).collect::<Vec<u64>>();
    assert_eq!(
        scc_packed(&silent(&words_a), &silent(&words_b), length),
        -1.0
    );
}

#[test]
fn a_batch_keeps_the_correlation_of_rare_events() {
    // The first two streams never share their one event, the third repeats the first.
    let length = 1_280_000;
    let mut streams = vec![0u8; 3 * length];
    streams[0] = 1;
    streams[length + 1] = 1;
    streams[2 * length] = 1;
    let mut correlations = [0.0; 9];
    scc_batch_impl(&streams, 3, length, &mut correlations);
    assert_eq!(
        correlations,
        [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
    );
}

#[test]
fn packed_capacity_errors_return_nan() {
    assert!(scc_packed(&[0], &[0], 65).is_nan());
    let result = precision_packed(&[0], 65);
    assert!(result.0.is_nan() && result.1.is_nan());
    assert!(scc_packed(&[], &[], 1).is_nan());
    let result = precision_packed(&[], usize::MAX);
    assert!(result.0.is_nan() && result.1.is_nan());
}

#[test]
fn ffi_capacity_errors_preserve_output_values() {
    let mut probability = 7.0;
    let mut variance = 11.0;
    // SAFETY: Integration test passes valid aligned stack/Vec buffers with matching lengths.
    unsafe {
        assert!(compute_scc_packed(std::ptr::null(), std::ptr::null(), 0, 0, 1).is_nan());
        assert!(!compute_precision_packed(
            std::ptr::null(),
            0,
            0,
            1,
            &mut probability,
            &mut variance
        ));
    }
    assert_eq!((probability, variance), (7.0, 11.0));
}

#[test]
fn ffi_statistics_use_only_declared_prefix_bits() {
    let data = [0xffff_ffff_ffff_fff5, u64::MAX];
    let mut probability = -1.0;
    let mut variance = -1.0;
    // SAFETY: Integration test passes valid aligned stack/Vec buffers with matching lengths.
    unsafe {
        assert!(compute_precision_packed(
            data.as_ptr(),
            2,
            2,
            4,
            &mut probability,
            &mut variance
        ));
        assert_eq!(
            compute_scc_packed(data.as_ptr(), data.as_ptr(), 2, 2, 4),
            1.0
        );
    }
    assert_eq!((probability, variance), (0.5, 0.0625));
}

#[test]
fn nonbinary_bytes_are_boolean_observations() {
    let a = [2, 0, 128, 0];
    let b = [1, 0, 255, 0];
    assert_eq!(scc_bytes(&a, &b), 1.0);
    assert_eq!(
        // SAFETY: Integration test passes valid aligned stack/Vec buffers with matching lengths.
        unsafe { compute_scc_f64(a.as_ptr(), b.as_ptr(), 4, 4) },
        1.0
    );
    let observations = [255, 0, 2, 0];
    assert_eq!(
        // SAFETY: Integration test passes valid aligned stack/Vec buffers with matching lengths.
        unsafe { compute_precision_f64(observations.as_ptr(), 4, 4) },
        0.5
    );
}

#[test]
fn packed_boundaries_match_independent_bit_observations() {
    let a = [0xaaaa_aaaa_aaaa_aaa5, 0xf0f0_f0f0_f0f0_f0f0, u64::MAX];
    let b = [0x1234_5678_9abc_def0, 0x5555_5555_5555_5555, 0];
    for bits in [0usize, 1, 4, 63, 64, 65, 127, 128, 129] {
        let a_bytes: Vec<u8> = (0..bits)
            .map(|i| ((a[i / 64] >> (i % 64)) & 1) as u8)
            .collect();
        let b_bytes: Vec<u8> = (0..bits)
            .map(|i| ((b[i / 64] >> (i % 64)) & 1) as u8)
            .collect();
        let expected = if bits == 0 {
            0.0
        } else {
            a_bytes.iter().map(|&x| x as usize).sum::<usize>() as f64 / bits as f64
        };
        let (p, variance) = precision_packed(&a, bits);
        assert_eq!(p, expected);
        assert!(variance.is_finite() && variance >= 0.0);
        assert_eq!(scc_packed(&a, &b, bits), scc_bytes(&a_bytes, &b_bytes));
        let mut ffi_p = -1.0;
        let mut ffi_v = -1.0;
        // SAFETY: Integration test passes valid aligned stack/Vec buffers with matching lengths.
        unsafe {
            assert!(compute_precision_packed(
                a.as_ptr(),
                a.len(),
                a.len(),
                bits,
                &mut ffi_p,
                &mut ffi_v
            ));
        }
        assert_eq!((ffi_p, ffi_v), (p, variance));
    }
}

#[test]
fn ffi_invalid_capacity_or_tokens_do_not_write_outputs() {
    let data = [0u64];
    let mut p = 3.0;
    let mut v = 5.0;
    for (validated, bits) in [(2usize, 1usize), (1, 65), (1, usize::MAX)] {
        // SAFETY: Integration test passes valid aligned stack/Vec buffers with matching lengths.
        unsafe {
            assert!(compute_scc_packed(data.as_ptr(), data.as_ptr(), 1, validated, bits).is_nan());
            assert!(!compute_precision_packed(
                data.as_ptr(),
                1,
                validated,
                bits,
                &mut p,
                &mut v
            ));
        }
        assert_eq!((p, v), (3.0, 5.0));
    }
    // SAFETY: Integration test passes valid aligned stack/Vec buffers with matching lengths.
    unsafe {
        assert_eq!(
            compute_scc_packed(std::ptr::null(), std::ptr::null(), 0, 0, 0),
            0.0
        );
        assert!(compute_precision_packed(
            std::ptr::null(),
            0,
            0,
            0,
            &mut p,
            &mut v
        ));
    }
    assert_eq!((p, v), (0.0, 0.0));
}

#[test]
fn every_nonzero_byte_counts_once_regardless_of_alignment() {
    for offset in 0..8 {
        let mut data = vec![0u8; offset];
        data.extend(0..=255);
        let observed = &data[offset..];
        let probability =
            // SAFETY: Integration test passes valid aligned stack/Vec buffers with matching lengths.
            unsafe { compute_precision_f64(observed.as_ptr(), observed.len(), observed.len()) };
        assert_eq!(probability, 255.0 / 256.0);
    }
}

#[test]
fn byte_statistics_match_the_packed_ones_of_the_same_observations() {
    let words = [0xaaaa_aaaa_aaaa_aaa5, 0xf0f0_f0f0_f0f0_f0f0, 0, u64::MAX];
    let bytes: Vec<u8> = (0..256)
        .map(|i| ((words[i / 64] >> (i % 64)) & 1) as u8 * 200)
        .collect();
    for bits in [0usize, 1, 63, 64, 65, 200, 256] {
        assert_eq!(
            precision_bytes(&bytes[..bits]),
            precision_packed(&words, bits)
        );
    }
    let packed: Vec<i64> = histogram_u64_vec(&words)
        .iter()
        .map(|&count| count as i64)
        .collect();
    assert_eq!(histogram_bytes(&bytes, 64), Some(packed));
}

#[test]
fn a_byte_histogram_keeps_the_shorter_last_word_and_needs_a_word() {
    assert_eq!(histogram_bytes(&[9, 0, 7, 1, 1], 2), Some(vec![0, 2, 1]));
    assert_eq!(histogram_bytes(&[9, 0, 7], 0), None);
}
