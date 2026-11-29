// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — bench_avx2_popcount.rs

//! Direct AVX2 throughput consumer, including scalar parity before timing.
//!
//! Run with operation (popcount/and/xor), word count and iteration count.
//! CSV output reports elapsed wall nanoseconds and a consumed checksum.

use std::hint::black_box;
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
use sc_neurocore_engine::simd::avx2::{
    fused_and_popcount_avx2, fused_xor_popcount_avx2, popcount_avx2,
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_adapter(a: &[u64], _b: &[u64]) -> u64 {
    popcount_avx2(a)
}

#[cfg(target_arch = "x86_64")]
fn main() {
    if !std::is_x86_feature_detected!("avx2") {
        eprintln!("native AVX2 is required for this consumer");
        std::process::exit(2);
    }
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 4, "expected operation, words and iterations");
    let words: usize = args[2].parse().expect("word count must be integral");
    let iterations: u64 = args[3].parse().expect("iteration count must be integral");
    assert!(iterations > 0, "iteration count must be positive");
    let kernel: unsafe fn(&[u64], &[u64]) -> u64 = match args[1].as_str() {
        "popcount" => count_adapter,
        "and" => fused_and_popcount_avx2,
        "xor" => fused_xor_popcount_avx2,
        _ => panic!("operation must be popcount, and or xor"),
    };
    let mut state = 0x0123_4567_89ab_cdef_u64;
    let mut make = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let a: Vec<u64> = (0..words).map(|_| make()).collect();
    let b: Vec<u64> = (0..words).map(|_| make()).collect();
    let reference: u64 = match args[1].as_str() {
        "popcount" => a.iter().map(|w| u64::from(w.count_ones())).sum(),
        "and" => a
            .iter()
            .zip(&b)
            .map(|(x, y)| u64::from((x & y).count_ones()))
            .sum(),
        _ => a
            .iter()
            .zip(&b)
            .map(|(x, y)| u64::from((x ^ y).count_ones()))
            .sum(),
    };
    // SAFETY: AVX2 was detected above; all borrowed inputs remain alive.
    assert_eq!(unsafe { kernel(&a, &b) }, reference);
    let mut checksum = 0_u64;
    for _ in 0..4 {
        // SAFETY: The same detected feature and owned input lifetimes hold.
        black_box(unsafe { kernel(black_box(&a), black_box(&b)) });
    }
    let start = Instant::now();
    for _ in 0..iterations {
        // SAFETY: The same detected feature and owned input lifetimes hold.
        checksum =
            checksum.wrapping_add(black_box(unsafe { kernel(black_box(&a), black_box(&b)) }));
    }
    let elapsed = start.elapsed().as_nanos();
    assert_eq!(checksum, reference.wrapping_mul(iterations));
    println!("{},{words},{iterations},{elapsed},{checksum}", args[1]);
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    eprintln!("this consumer requires native x86-64 AVX2");
    std::process::exit(2);
}
