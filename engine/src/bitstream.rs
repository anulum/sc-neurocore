// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Bitstream Operations

//! # Bitstream Operations
//!
//! Core bitstream packing and logic primitives for stochastic computing.
//! Probabilities are represented as packed Bernoulli bitstreams stored in `u64` words.

use rand::{Rng, RngExt};

use crate::simd;

mod hdc;

/// Packed bitstream tensor with original bit length metadata.
#[derive(Clone, Debug)]
pub struct BitStreamTensor {
    /// Packed words containing bitstream data.
    pub data: Vec<u64>,
    /// Original unpacked bit length.
    pub length: usize,
}

impl BitStreamTensor {
    /// Create a tensor from pre-packed words.
    pub fn from_words(data: Vec<u64>, length: usize) -> Self {
        assert!(length > 0, "bitstream length must be > 0");
        Self { data, length }
    }

    // ── HDC / VSA primitives ─────────────────────────────────────────

    /// HDC BIND: In-place XOR with another tensor.
    pub fn xor_inplace(&mut self, other: &BitStreamTensor) {
        assert_eq!(
            self.length, other.length,
            "Bitstream lengths must match for XOR."
        );
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a ^= *b;
        }
    }

    /// HDC BIND: XOR returning a new tensor.
    pub fn xor(&self, other: &BitStreamTensor) -> BitStreamTensor {
        self.try_xor(other)
            .expect("cannot allocate packed XOR output")
    }

    /// HDC PERMUTE: Cyclic right rotation by `shift` bits.
    ///
    /// Rotates the entire logical bitstream, handling cross-word boundaries.
    pub fn rotate_right(&mut self, shift: usize) {
        self.try_rotate_right(shift)
            .expect("cannot allocate packed rotation output");
    }

    /// HDC SIMILARITY: Normalized Hamming distance (0.0 = identical, 1.0 = opposite).
    pub fn hamming_distance(&self, other: &BitStreamTensor) -> f32 {
        assert_eq!(
            self.length, other.length,
            "Bitstream lengths must match for Hamming distance."
        );
        let xor_count: u64 = crate::simd::fused_xor_popcount_dispatch(&self.data, &other.data);
        xor_count as f32 / self.length as f32
    }

    /// HDC BUNDLE: Majority vote across N tensors.
    ///
    /// Bit is 1 if a strict majority (> N/2) of inputs have it set.
    /// Optimized bitwise implementation using full adders.
    pub fn bundle(vectors: &[&BitStreamTensor]) -> BitStreamTensor {
        Self::try_bundle(vectors).expect("cannot allocate packed bundle output")
    }
}

/// Pack a `0/1` byte slice into `u64` words.
pub fn pack(bits: &[u8]) -> BitStreamTensor {
    let length = bits.len();
    let words = length.div_ceil(64);
    let mut data = vec![0_u64; words];

    for (idx, bit) in bits.iter().copied().enumerate() {
        if bit != 0 {
            data[idx / 64] |= 1_u64 << (idx % 64);
        }
    }

    BitStreamTensor { data, length }
}

/// Portable fast pack: processes 8 bytes into one output byte at a time.
pub fn pack_fast(bits: &[u8]) -> BitStreamTensor {
    let length = bits.len();
    let words = length.div_ceil(64);
    let mut data = vec![0_u64; words];
    pack_fast_into(bits, &mut data).expect("packed output length matches input");

    BitStreamTensor { data, length }
}

/// Pack into caller-owned words without allocating intermediate storage.
///
/// Every nonzero byte becomes one set bit, least-significant bit first.
/// The output must have exactly `ceil(bits.len() / 64)` words. A mismatched
/// length returns an error before any output is changed. Successful packing
/// overwrites every word and clears unused high bits in a partial final word.
pub fn pack_fast_into(bits: &[u8], data: &mut [u64]) -> Result<(), &'static str> {
    if data.len() != bits.len().div_ceil(64) {
        return Err("packed output length must equal ceil(input length / 64)");
    }

    for (word_idx, word) in data.iter_mut().enumerate() {
        let base = word_idx * 64;
        let chunk = &bits[base..std::cmp::min(base + 64, bits.len())];
        *word = 0;

        for (byte_idx, byte_chunk) in chunk.chunks(8).enumerate() {
            let mut packed_byte: u8 = 0;
            for (bit_idx, &bit) in byte_chunk.iter().enumerate() {
                packed_byte |= u8::from(bit != 0) << bit_idx;
            }
            *word |= (packed_byte as u64) << (byte_idx * 8);
        }
    }

    Ok(())
}

/// Unpack a packed tensor back into a `0/1` byte vector.
pub fn unpack(tensor: &BitStreamTensor) -> Vec<u8> {
    let mut bits = vec![0_u8; tensor.length];

    for (idx, bit) in bits.iter_mut().enumerate().take(tensor.length) {
        let word = tensor.data[idx / 64];
        *bit = ((word >> (idx % 64)) & 1) as u8;
    }

    bits
}

/// Compute bitwise-AND between two packed tensors.
pub fn bitwise_and(a: &BitStreamTensor, b: &BitStreamTensor) -> BitStreamTensor {
    assert_eq!(
        a.length, b.length,
        "Bitstream lengths must match for bitwise AND."
    );
    assert_eq!(
        a.data.len(),
        b.data.len(),
        "Packed bitstream shapes must match for bitwise AND."
    );

    let data = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(lhs, rhs)| lhs & rhs)
        .collect();

    BitStreamTensor {
        data,
        length: a.length,
    }
}

/// Portable SWAR popcount for a single `u64` word.
pub fn swar_popcount_word(mut x: u64) -> u64 {
    x = x.wrapping_sub((x >> 1) & 0x5555_5555_5555_5555);
    x = (x & 0x3333_3333_3333_3333) + ((x >> 2) & 0x3333_3333_3333_3333);
    x = (x + (x >> 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x.wrapping_mul(0x0101_0101_0101_0101) >> 56
}

/// Portable popcount over a packed word slice.
pub fn popcount_words_portable(data: &[u64]) -> u64 {
    data.iter().copied().map(swar_popcount_word).sum()
}

/// Popcount of all bits set in a packed tensor.
pub fn popcount(tensor: &BitStreamTensor) -> u64 {
    popcount_words_portable(&tensor.data)
}

/// Generate an unpacked Bernoulli bitstream from a probability.
///
/// Values are clamped into `[0, 1]` before sampling.
pub fn bernoulli_stream<R: Rng + ?Sized>(prob: f64, length: usize, rng: &mut R) -> Vec<u8> {
    let p = prob.clamp(0.0, 1.0);
    let mut out = vec![0_u8; length];
    for bit in &mut out {
        *bit = if rng.random::<f64>() < p { 1 } else { 0 };
    }
    out
}

/// Generate a packed Bernoulli bitstream directly into `u64` words.
///
/// This is bit-identical to `pack(&bernoulli_stream(...)).data` for the same
/// RNG state while avoiding the intermediate `Vec<u8>` allocation.
pub fn bernoulli_packed<R: Rng + ?Sized>(prob: f64, length: usize, rng: &mut R) -> Vec<u64> {
    try_bernoulli_packed(prob, length, rng).expect("cannot allocate packed bitstream")
}

/// Generate a packed Bernoulli bitstream with fallible storage allocation.
///
/// Sampling, clamping and RNG consumption match [`bernoulli_packed`]. Empty
/// streams remain valid. Allocation failure returns before consuming RNG state.
///
/// # Errors
///
/// Returns the allocator's reservation error when the packed words cannot fit.
pub fn try_bernoulli_packed<R: Rng + ?Sized>(
    prob: f64,
    length: usize,
    rng: &mut R,
) -> Result<Vec<u64>, std::collections::TryReserveError> {
    let words = length.div_ceil(64);
    let mut data = Vec::new();
    data.try_reserve_exact(words)?;
    data.resize(words, 0_u64);
    bernoulli_packed_into(prob, length, rng, &mut data)
        .expect("packed output length matches requested bits");
    Ok(data)
}

/// Sample scalar Bernoulli bits into caller-owned words without allocating.
///
/// Clamp probabilities to `[0, 1]` and retain one f64 draw per logical bit,
/// including clamped endpoints and NaN. Overwrite every word and clear high
/// tail bits. A mismatched word count is refused before output or RNG mutation.
pub fn bernoulli_packed_into<R: Rng + ?Sized>(
    prob: f64,
    length: usize,
    rng: &mut R,
    data: &mut [u64],
) -> Result<(), &'static str> {
    if data.len() != length.div_ceil(64) {
        return Err("packed output length must equal ceil(input length / 64)");
    }
    let p = prob.clamp(0.0, 1.0);
    for (word_idx, word) in data.iter_mut().enumerate() {
        *word = 0;
        let bits_in_word = std::cmp::min(64, length.saturating_sub(word_idx * 64));
        for bit in 0..bits_in_word {
            if rng.random::<f64>() < p {
                *word |= 1_u64 << bit;
            }
        }
    }
    Ok(())
}

/// A probability split into a byte threshold and the rest below one 256th.
///
/// One random byte settles a bit unless it equals the threshold. Such a tie, one byte in
/// 256, is a one with the probability `rest`, so a bit is set with the full probability
/// `(whole + rest) / 256`. A multiple of 1/256 has no rest and needs no further draw.
struct ByteThreshold {
    whole: u8,
    rest: f64,
}

impl ByteThreshold {
    /// Split a probability between zero and one. NaN sets no bit.
    fn new(prob: f64) -> Self {
        let scaled = prob * 256.0;
        let whole = scaled as u8;
        Self {
            whole,
            rest: scaled - f64::from(whole),
        }
    }

    /// Turn 64 random bytes a word into words, then settle their ties in the order of the bits.
    ///
    /// `compare` sets the bits of the bytes below a threshold; `valid` masks the bits of a word.
    fn sample<R: Rng + ?Sized>(
        &self,
        bytes: &[u8],
        words: &mut [u64],
        valid: u64,
        compare: impl Fn(&[u8], u8, &mut [u64]),
        rng: &mut R,
    ) {
        compare(bytes, self.whole, words);
        if self.rest > 0.0 {
            let mut reached = [u64::MAX; 16];
            if let Some(next) = self.whole.checked_add(1) {
                compare(bytes, next, &mut reached[..words.len()]);
            }
            for (word, reached) in words.iter_mut().zip(reached) {
                let mut ties = reached & !*word & valid;
                while ties != 0 {
                    if rng.random::<f64>() < self.rest {
                        *word |= ties.isolate_lowest_one();
                    }
                    ties &= ties - 1;
                }
            }
        }
    }
}

/// Set the bits of the bytes below the threshold, 64 bytes a word, the last word may be shorter.
fn compare_portable(bytes: &[u8], threshold: u8, words: &mut [u64]) {
    for (word, bytes) in words.iter_mut().zip(bytes.chunks(64)) {
        *word = bytes.iter().enumerate().fold(0, |word, (bit, &byte)| {
            word | u64::from(byte < threshold) << bit
        });
    }
}

/// Do the same for full words with the fastest comparison of the host.
fn compare_simd(bytes: &[u8], threshold: u8, words: &mut [u64]) {
    if words.len() == 16 {
        simd::bernoulli_compare_batch_1024(bytes, threshold, words);
    } else {
        for (word, bytes) in words.iter_mut().zip(bytes.as_chunks::<64>().0) {
            *word = simd_bernoulli_compare_exposed(bytes, threshold);
        }
    }
}

/// Draw `length` Bernoulli bits and hand over each packed word with its index.
///
/// The bytes of 16 words are drawn together, then the ties of these words. The words after
/// the last full batch are drawn one by one. A probability at or beyond an end of `[0, 1]`
/// draws nothing.
fn sample_words<R: Rng + ?Sized>(
    prob: f64,
    length: usize,
    rng: &mut R,
    compare: impl Fn(&[u8], u8, &mut [u64]),
    mut done: impl FnMut(usize, u64),
) {
    let (full, tail) = (length / 64, length % 64);
    let tail_mask = (1_u64 << tail) - 1;
    if prob <= 0.0 || prob >= 1.0 {
        let ones = prob >= 1.0;
        (0..full).for_each(|index| done(index, if ones { u64::MAX } else { 0 }));
        if tail > 0 {
            done(full, if ones { tail_mask } else { 0 });
        }
        return;
    }
    let threshold = ByteThreshold::new(prob);
    let mut bytes = [0_u8; 1024];
    let mut words = [0_u64; 16];
    let mut index = 0;
    while index < full {
        let count = if full - index >= 16 { 16 } else { 1 };
        let (bytes, words) = (&mut bytes[..count * 64], &mut words[..count]);
        rng.fill(&mut *bytes);
        threshold.sample(bytes, words, u64::MAX, &compare, rng);
        for &word in words.iter() {
            done(index, word);
            index += 1;
        }
    }
    if tail > 0 {
        rng.fill(&mut bytes[..tail]);
        threshold.sample(
            &bytes[..tail],
            &mut words[..1],
            tail_mask,
            compare_portable,
            rng,
        );
        done(full, words[0]);
    }
}

/// Fast packed Bernoulli generation using byte-threshold comparison.
///
/// Instead of generating one f64 (8 bytes) per bit and comparing, this generates one u8
/// (1 byte) per bit via `rng.fill()` and compares it against `(prob * 256.0) as u8`. A byte
/// that equals the threshold, one in 256, is settled by an f64 draw against the rest of the
/// probability, so the bits follow the full probability and not its first 8 binary places.
///
/// This uses about 8x less RNG bandwidth than `bernoulli_packed`.
///
/// The output is NOT bit-identical to `bernoulli_packed` for the
/// same RNG state.
pub fn bernoulli_packed_fast<R: Rng + ?Sized>(prob: f64, length: usize, rng: &mut R) -> Vec<u64> {
    let mut data = vec![0_u64; length.div_ceil(64)];
    sample_words(prob, length, rng, compare_portable, |index, word| {
        data[index] = word;
    });
    data
}

/// SIMD-accelerated packed Bernoulli generation.
///
/// The bits and the draws are those of `bernoulli_packed_fast`; the threshold comparison
/// of full 64-bit words is vectorised.
pub fn bernoulli_packed_simd<R: Rng + ?Sized>(prob: f64, length: usize, rng: &mut R) -> Vec<u64> {
    let words = length.div_ceil(64);
    let mut data = vec![0_u64; words];
    bernoulli_packed_simd_into(prob, length, rng, &mut data)
        .expect("packed output length matches requested bits");
    data
}

/// Sample SIMD byte-threshold Bernoulli bits into caller-owned words.
///
/// Retain the 1024-byte batches, 64-byte remainder words, partial-tail draws
/// and clamped endpoint behavior of [`bernoulli_packed_simd`]. Empty streams
/// are valid. Refuse a mismatched word count before output or RNG mutation.
pub fn bernoulli_packed_simd_into<R: Rng + ?Sized>(
    prob: f64,
    length: usize,
    rng: &mut R,
    data: &mut [u64],
) -> Result<(), &'static str> {
    if data.len() != length.div_ceil(64) {
        return Err("packed output length must equal ceil(input length / 64)");
    }
    sample_words(prob, length, rng, compare_simd, |index, word| {
        data[index] = word;
    });
    Ok(())
}

/// Fused encode+AND+popcount without materializing encoded input words.
///
/// Semantically equivalent to:
/// 1. `encoded = bernoulli_packed_simd(prob, length, rng)`
/// 2. `sum(popcount(encoded[word] & weight_words[word]))`
///
/// Missing words of the weights count as zero.
pub fn encode_and_popcount<R: Rng + ?Sized>(
    weight_words: &[u64],
    prob: f64,
    length: usize,
    rng: &mut R,
) -> u64 {
    let mut total = 0_u64;
    sample_words(prob, length, rng, compare_simd, |index, word| {
        let weights = weight_words.get(index).copied().unwrap_or(0);
        total += u64::from((word & weights).count_ones());
    });
    total
}

/// Compare 64 bytes against a threshold and return a packed bit mask.
#[inline]
pub fn simd_bernoulli_compare_exposed(buf: &[u8], threshold: u8) -> u64 {
    debug_assert!(buf.len() >= 64, "buffer must contain at least 64 bytes");

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") {
            // SAFETY: Runtime feature-gated.
            return unsafe { simd::avx512::bernoulli_compare_avx512(buf, threshold) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature-gated.
            let lo = unsafe { simd::avx2::bernoulli_compare_avx2(&buf[0..32], threshold) };
            // SAFETY: Runtime feature-gated.
            let hi = unsafe { simd::avx2::bernoulli_compare_avx2(&buf[32..64], threshold) };
            return (lo as u64) | ((hi as u64) << 32);
        }
    }

    let mut mask = 0_u64;
    for (bit, &rb) in buf.iter().take(64).enumerate() {
        if rb < threshold {
            mask |= 1_u64 << bit;
        }
    }
    mask
}

/// Encode a flat matrix of probabilities into packed Bernoulli bitstreams.
///
/// Each value is clamped into `[0, 1]` before sampling.
pub fn encode_matrix_prob_to_packed<R: Rng + ?Sized>(
    values: &[f64],
    rows: usize,
    cols: usize,
    length: usize,
    words: usize,
    rng: &mut R,
) -> Vec<Vec<u64>> {
    let mut packed = Vec::with_capacity(rows * cols);
    for value in values.iter().take(rows * cols) {
        let mut row = bernoulli_packed_simd(*value, length, rng);
        row.resize(words, 0);
        packed.push(row);
    }
    packed
}

#[cfg(test)]
mod tests {
    use super::{
        bernoulli_packed, bernoulli_packed_fast, bernoulli_packed_simd, bernoulli_stream,
        bitwise_and, encode_and_popcount, pack, pack_fast, popcount, unpack,
    };

    #[test]
    fn pack_unpack_roundtrip() {
        let bits = vec![1, 0, 1, 1, 0, 1, 0, 0, 1];
        let packed = pack(&bits);
        let unpacked = unpack(&packed);
        assert_eq!(bits, unpacked);
    }

    #[test]
    fn pack_fast_matches_pack() {
        let cases = [0_usize, 1, 7, 8, 9, 63, 64, 65, 127, 128, 256, 1025];
        for length in cases {
            let bits: Vec<u8> = (0..length).map(|i| ((i * 7 + 3) % 2) as u8).collect();
            let slow = pack(&bits);
            let fast = pack_fast(&bits);
            assert_eq!(fast.length, slow.length);
            assert_eq!(fast.data, slow.data, "Mismatch at length={length}");
        }
    }

    #[test]
    fn pack_fast_roundtrip() {
        let bits: Vec<u8> = (0..2048).map(|i| ((i * 5 + 1) % 2) as u8).collect();
        let packed = pack_fast(&bits);
        let unpacked = unpack(&packed);
        assert_eq!(bits, unpacked);
    }

    #[test]
    fn and_and_popcount() {
        let a = pack(&[1, 0, 1, 1, 0, 0, 1, 1]);
        let b = pack(&[1, 1, 1, 0, 0, 1, 1, 0]);
        let c = bitwise_and(&a, &b);
        assert_eq!(unpack(&c), vec![1, 0, 1, 0, 0, 0, 1, 0]);
        assert_eq!(popcount(&c), 3);
    }

    #[test]
    fn bernoulli_packed_matches_stream_then_pack() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let prob = 0.35;
        let length = 200;

        let mut rng1 = ChaCha8Rng::seed_from_u64(999);
        let stream = bernoulli_stream(prob, length, &mut rng1);
        let packed_via_stream = pack(&stream).data;

        let mut rng2 = ChaCha8Rng::seed_from_u64(999);
        let packed_direct = bernoulli_packed(prob, length, &mut rng2);

        assert_eq!(
            packed_via_stream, packed_direct,
            "bernoulli_packed must produce bit-identical output"
        );
    }

    #[test]
    fn bernoulli_packed_fast_statistics() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let prob = 0.35;
        let length = 10_000;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let packed = bernoulli_packed_fast(prob, length, &mut rng);
        let count: u64 = packed.iter().map(|w| w.count_ones() as u64).sum();
        let measured = count as f64 / length as f64;
        assert!(
            (measured - prob).abs() < 0.03,
            "Expected ~{prob}, got {measured}"
        );
    }

    #[test]
    fn bernoulli_packed_fast_deterministic() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut rng1 = ChaCha8Rng::seed_from_u64(99);
        let a = bernoulli_packed_fast(0.5, 512, &mut rng1);

        let mut rng2 = ChaCha8Rng::seed_from_u64(99);
        let b = bernoulli_packed_fast(0.5, 512, &mut rng2);

        assert_eq!(a, b, "Same seed must produce identical output");
    }

    #[test]
    fn bernoulli_packed_simd_statistics() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let prob = 0.35;
        let length = 10_000;
        let mut rng = ChaCha8Rng::seed_from_u64(1337);
        let packed = bernoulli_packed_simd(prob, length, &mut rng);
        let count: u64 = packed.iter().map(|w| w.count_ones() as u64).sum();
        let measured = count as f64 / length as f64;
        assert!(
            (measured - prob).abs() < 0.03,
            "Expected ~{prob}, got {measured}"
        );
    }

    #[test]
    fn a_fast_stream_holds_the_full_probability() {
        use rand::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        // A threshold of 8 bits turned 0.0039 into 0 and 0.999 into 255/256.
        let length = 1 << 22;
        for (index, prob) in [0.0039, 0.1, 0.35, 0.999].into_iter().enumerate() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(7 + index as u64);
            let ones: u64 = bernoulli_packed_simd(prob, length, &mut rng)
                .iter()
                .map(|word| u64::from(word.count_ones()))
                .sum();
            let error = ones as f64 / length as f64 - prob;
            let deviation = (prob * (1.0 - prob) / length as f64).sqrt();
            assert!(
                error.abs() < 5.0 * deviation,
                "{prob}: {error} against {deviation}"
            );
        }
    }

    #[test]
    fn bernoulli_packed_simd_deterministic() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut rng1 = ChaCha8Rng::seed_from_u64(2026);
        let a = bernoulli_packed_simd(0.5, 1024, &mut rng1);

        let mut rng2 = ChaCha8Rng::seed_from_u64(2026);
        let b = bernoulli_packed_simd(0.5, 1024, &mut rng2);

        assert_eq!(a, b, "Same seed must produce identical output");
    }

    #[test]
    fn encode_and_popcount_matches_materialized() {
        use rand::{RngExt, SeedableRng};
        use rand_xoshiro::Xoshiro256PlusPlus;

        for (prob, length) in [0.41, 0.999, -1.0, 1.0]
            .into_iter()
            .flat_map(|prob| [63_usize, 64, 65, 1003, 1024, 2111].map(|length| (prob, length)))
        {
            let words = length.div_ceil(64);
            let weights: Vec<u64> = (0..words)
                .map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_A5A5_5A5A_5A5A)
                .collect();

            let mut rng1 = Xoshiro256PlusPlus::seed_from_u64(2026);
            let fused = encode_and_popcount(&weights, prob, length, &mut rng1);

            let mut rng2 = Xoshiro256PlusPlus::seed_from_u64(2026);
            let encoded = bernoulli_packed_simd(prob, length, &mut rng2);
            let expected: u64 = encoded
                .iter()
                .zip(weights.iter())
                .map(|(&e, &w)| (e & w).count_ones() as u64)
                .sum();

            assert_eq!(fused, expected, "Mismatch at prob={prob}, length={length}");
            assert_eq!(rng1.random::<u64>(), rng2.random::<u64>());
        }
    }
}
