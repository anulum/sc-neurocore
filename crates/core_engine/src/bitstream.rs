// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Bitstream Type & Encoding
// Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)

//! Packed bitstream representation and encoding utilities.
//!
//! Layout-compatible with `engine::BitStreamTensor`: probabilities stored as
//! packed Bernoulli bitstreams in `u64` words, little-endian bit ordering.

/// Packed bitstream with length metadata.
///
/// Each bit position represents one Bernoulli sample. Bits are packed
/// into `u64` words in little-endian order (bit 0 of word 0 = sample 0).
#[derive(Clone, Debug, PartialEq)]
pub struct Bitstream {
    pub data: Vec<u64>,
    pub length: usize,
}

impl Bitstream {
    /// Create from pre-packed words, returning `None` if `data` has fewer words
    /// than required for `length`. Excess words are truncated and unused
    /// trailing bits in the final word are zero-masked.
    pub fn try_from_words(mut data: Vec<u64>, length: usize) -> Option<Self> {
        let required_words = length.div_ceil(64);
        if data.len() < required_words {
            return None;
        }
        data.truncate(required_words);
        let trailing = length % 64;
        if trailing > 0 {
            if let Some(last) = data.last_mut() {
                *last &= (1u64 << trailing) - 1;
            }
        }
        Some(Self { data, length })
    }

    /// Create from pre-packed words, truncating excess words and masking unused
    /// trailing bits beyond `length`.
    ///
    /// # Panics
    /// Panics if `data.len() < length.div_ceil(64)`.
    pub fn from_words(data: Vec<u64>, length: usize) -> Self {
        Self::try_from_words(data, length).expect("insufficient words for bitstream length")
    }

    /// Create an all-zeros bitstream of given length.
    pub fn zeros(length: usize) -> Self {
        Self {
            data: vec![0u64; length.div_ceil(64)],
            length,
        }
    }

    /// Create an all-zeros bitstream, or return `None` if the memory for it is refused.
    pub fn try_zeros(length: usize) -> Option<Self> {
        let words = length.div_ceil(64);
        let mut data = Vec::new();
        data.try_reserve_exact(words).ok()?;
        data.resize(words, 0);
        Some(Self { data, length })
    }

    /// Create an all-ones bitstream of given length.
    pub fn ones(length: usize) -> Self {
        let words = length.div_ceil(64);
        let mut data = vec![u64::MAX; words];
        let trailing = length % 64;
        if trailing > 0 {
            data[words - 1] = (1u64 << trailing) - 1;
        }
        Self { data, length }
    }

    /// Population count: number of 1-bits in the stream.
    pub fn popcount(&self) -> u64 {
        self.data.iter().map(|w| w.count_ones() as u64).sum()
    }

    /// Estimated probability: popcount / length.
    pub fn probability(&self) -> f64 {
        if self.length == 0 {
            return 0.0;
        }
        self.popcount() as f64 / self.length as f64
    }

    /// Bitwise AND (SC multiplication).
    pub fn sc_and(&self, other: &Bitstream) -> Bitstream {
        assert_eq!(self.length, other.length, "bitstream length mismatch");
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| a & b)
            .collect();
        Bitstream {
            data,
            length: self.length,
        }
    }

    /// Bitwise MUX addition: out[i] = if select[i] then a[i] else b[i].
    ///
    /// SC-domain scaled addition: P(out) ≈ P(sel) * P(a) + (1 - P(sel)) * P(b).
    pub fn sc_mux(&self, other: &Bitstream, select: &Bitstream) -> Bitstream {
        assert_eq!(self.length, other.length, "bitstream length mismatch");
        assert_eq!(self.length, select.length, "select length mismatch");
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .zip(select.data.iter())
            .map(|((&a, &b), &s)| (a & s) | (b & !s))
            .collect();
        Bitstream {
            data,
            length: self.length,
        }
    }

    /// Bitwise XOR (HDC bind operation).
    pub fn xor(&self, other: &Bitstream) -> Bitstream {
        assert_eq!(self.length, other.length, "bitstream length mismatch");
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| a ^ b)
            .collect();
        Bitstream {
            data,
            length: self.length,
        }
    }

    /// Saturating subtraction in SC domain: out = a AND NOT(b).
    pub fn sc_saturating_sub(&self, other: &Bitstream) -> Bitstream {
        assert_eq!(self.length, other.length, "bitstream length mismatch");
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| a & !b)
            .collect();
        Bitstream {
            data,
            length: self.length,
        }
    }

    /// Hamming distance (normalized, 0.0 = identical, 1.0 = opposite).
    pub fn hamming_distance(&self, other: &Bitstream) -> f64 {
        assert_eq!(self.length, other.length, "bitstream length mismatch");
        if self.length == 0 {
            return 0.0;
        }
        let xor_count: u64 = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| (a ^ b).count_ones() as u64)
            .sum();
        xor_count as f64 / self.length as f64
    }
}

/// Pack a `0/1` byte slice into a `Bitstream`.
pub fn pack(bits: &[u8]) -> Bitstream {
    let length = bits.len();
    let words = length.div_ceil(64);
    let mut data = vec![0u64; words];
    for (idx, &bit) in bits.iter().enumerate() {
        if bit != 0 {
            data[idx / 64] |= 1u64 << (idx % 64);
        }
    }
    Bitstream { data, length }
}

/// Unpack a `Bitstream` into a `0/1` byte vector.
pub fn unpack(bs: &Bitstream) -> Vec<u8> {
    let mut bits = vec![0u8; bs.length];
    for (idx, bit) in bits.iter_mut().enumerate() {
        *bit = ((bs.data[idx / 64] >> (idx % 64)) & 1) as u8;
    }
    bits
}

/// SCC that the counted ones of two streams of `length` bits give (Alaghi & Hayes, 2013).
///
/// Both parts of the fraction are taken times the squared length, so they are
/// whole numbers and rare events in long streams keep their correlation.
/// Returns 0.0 when the streams share exactly as many ones as independent ones
/// would; that includes empty streams and streams of equal bits.
fn correlation_from_counts(ones_a: u64, ones_b: u64, ones_in_both: u64, length: u64) -> f64 {
    let independent = u128::from(ones_a) * u128::from(ones_b);
    let observed = u128::from(ones_in_both) * u128::from(length);
    if observed > independent {
        let most = u128::from(ones_a.min(ones_b)) * u128::from(length);
        (observed - independent) as f64 / (most - independent) as f64
    } else if observed < independent {
        let shared = (u128::from(ones_a) + u128::from(ones_b)).saturating_sub(u128::from(length));
        let least = shared * u128::from(length);
        -((independent - observed) as f64 / (independent - least) as f64)
    } else {
        0.0
    }
}

/// Stochastic Cross-Correlation (SCC) between two bitstreams.
///
/// SCC = (P(A∧B) - P(A)*P(B)) / denominator, where denominator depends
/// on the sign of the numerator (Alaghi & Hayes, 2013).
///
/// Returns 0.0 for uncorrelated streams, +1.0 for maximally correlated,
/// -1.0 for maximally anti-correlated.
pub fn scc(a: &Bitstream, b: &Bitstream) -> f64 {
    assert_eq!(a.length, b.length, "bitstream length mismatch");
    let and_count: u64 = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(&x, &y)| (x & y).count_ones() as u64)
        .sum();
    correlation_from_counts(a.popcount(), b.popcount(), and_count, a.length as u64)
}

/// 16-bit LFSR encoder matching `engine::Lfsr16` semantics.
///
/// Polynomial: x^16 + x^14 + x^13 + x^11 + 1 (maximal length = 65535).
pub struct Lfsr16 {
    pub reg: u16,
}

impl Lfsr16 {
    /// Construct an LFSR with a non-zero seed, returning `None` for seed 0.
    pub fn try_new(seed: u16) -> Option<Self> {
        if seed == 0 {
            None
        } else {
            Some(Self { reg: seed })
        }
    }

    pub fn new(seed: u16) -> Self {
        Self::try_new(seed).expect("LFSR seed must be non-zero")
    }

    /// Advance one step and return the new register value.
    #[inline(always)]
    pub fn step(&mut self) -> u16 {
        let feedback =
            ((self.reg >> 15) ^ (self.reg >> 13) ^ (self.reg >> 12) ^ (self.reg >> 10)) & 1;
        self.reg = (self.reg << 1) | feedback;
        self.reg
    }

    /// Encode a probability (Q16 fixed-point threshold) into a bitstream.
    ///
    /// Compares LFSR output against `threshold` for `length` steps.
    /// Semantics match `engine::BitstreamEncoder::step`.
    pub fn encode(&mut self, threshold: u16, length: usize) -> Bitstream {
        let mut stream = Bitstream::zeros(length);
        self.encode_into(threshold, &mut stream);
        stream
    }

    /// Encode as [`Lfsr16::encode`] does into a stream of zeros, for its whole length.
    pub fn encode_into(&mut self, threshold: u16, stream: &mut Bitstream) {
        for i in 0..stream.length {
            let bit = if self.reg < threshold { 1u64 } else { 0u64 };
            stream.data[i / 64] |= bit << (i % 64);
            self.step();
        }
    }
}

/// CORDIV stochastic division (Chen and Hayes, IEEE ISVLSI 2016), in the
/// package's contract form (`docs/hardware/sc_cordiv.md`, `sc_divide`,
/// `hdl/sc_cordiv.v` and the engine's `cordiv`). Per bit:
/// - X=1          → output 1
/// - X=0 and Y=1  → output 0
/// - X=0 and Y=0  → previous output (0 before the first bit)
///
/// Converges to P(X)/P(Y) when P(X) <= P(Y) and both streams are compared
/// against one shared random sequence, so that every 1 of X falls on a 1 of Y.
/// Independent streams converge to P(X) / (P(X) + P(Y) - P(X) P(Y)) instead.
pub fn cordiv(x: &Bitstream, y: &Bitstream) -> Bitstream {
    assert_eq!(x.length, y.length, "bitstream length mismatch");
    let mut result = Bitstream::zeros(x.length);
    cordiv_into(x, y, &mut result);
    result
}

/// Divide as [`cordiv`] does into a stream of zeros that is as long as both inputs.
pub fn cordiv_into(x: &Bitstream, y: &Bitstream, result: &mut Bitstream) {
    let mut prev_out: u8 = 0;

    for i in 0..x.length {
        let x_bit = ((x.data[i / 64] >> (i % 64)) & 1) as u8;
        let y_bit = ((y.data[i / 64] >> (i % 64)) & 1) as u8;

        let out_bit = if x_bit == 1 {
            1
        } else if y_bit == 1 {
            0
        } else {
            prev_out
        };
        prev_out = out_bit;

        if out_bit == 1 {
            result.data[i / 64] |= 1u64 << (i % 64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_roundtrip() {
        let bits = vec![1, 0, 1, 1, 0, 1, 0, 0, 1];
        let packed = pack(&bits);
        assert_eq!(unpack(&packed), bits);
    }

    #[test]
    fn pack_unpack_64_boundary() {
        let bits: Vec<u8> = (0..128).map(|i| (i % 2) as u8).collect();
        let packed = pack(&bits);
        assert_eq!(packed.data.len(), 2);
        assert_eq!(unpack(&packed), bits);
    }

    #[test]
    fn sc_and_multiplication() {
        let a = pack(&[1, 0, 1, 1, 0, 0, 1, 1]);
        let b = pack(&[1, 1, 1, 0, 0, 1, 1, 0]);
        let c = a.sc_and(&b);
        assert_eq!(unpack(&c), vec![1, 0, 1, 0, 0, 0, 1, 0]);
        assert_eq!(c.popcount(), 3);
    }

    #[test]
    fn sc_mux_addition() {
        let a = pack(&[1, 1, 1, 1, 0, 0, 0, 0]);
        let b = pack(&[0, 0, 0, 0, 1, 1, 1, 1]);
        let s = pack(&[1, 1, 0, 0, 1, 1, 0, 0]);
        let out = a.sc_mux(&b, &s);
        // sel=1: pick a, sel=0: pick b
        assert_eq!(unpack(&out), vec![1, 1, 0, 0, 0, 0, 1, 1]);
    }

    #[test]
    fn sc_saturating_sub() {
        let a = pack(&[1, 1, 1, 0, 0, 1]);
        let b = pack(&[0, 1, 0, 1, 0, 1]);
        let c = a.sc_saturating_sub(&b);
        assert_eq!(unpack(&c), vec![1, 0, 1, 0, 0, 0]);
    }

    #[test]
    fn popcount_and_probability() {
        let bs = pack(&[1, 0, 1, 1, 0]);
        assert_eq!(bs.popcount(), 3);
        assert!((bs.probability() - 0.6).abs() < 1e-10);
    }

    #[test]
    fn zeros_and_ones() {
        let z = Bitstream::zeros(100);
        assert_eq!(z.popcount(), 0);
        assert_eq!(z.length, 100);

        let o = Bitstream::ones(100);
        assert_eq!(o.popcount(), 100);

        let o65 = Bitstream::ones(65);
        assert_eq!(o65.popcount(), 65);
        assert_eq!(o65.data.len(), 2);
    }

    #[test]
    fn scc_identical_streams() {
        let a = pack(&[1, 0, 1, 1, 0, 0, 1, 0]);
        let corr = scc(&a, &a);
        assert!(
            (corr - 1.0).abs() < 1e-6,
            "SCC of identical streams should be 1.0, got {corr}"
        );
    }

    #[test]
    fn scc_anticorrelated_streams() {
        let a = pack(&[1, 0, 1, 0, 1, 0, 1, 0]);
        let b = pack(&[0, 1, 0, 1, 0, 1, 0, 1]);
        let corr = scc(&a, &b);
        assert!(
            (corr - (-1.0)).abs() < 1e-6,
            "SCC of anticorrelated streams should be -1.0, got {corr}"
        );
    }

    #[test]
    fn scc_keeps_rare_events_in_long_streams() {
        // One event in each stream, at different places, is full avoidance.
        for words in [2, 20_000, 160_000] {
            let mut first = vec![0u64; words];
            let mut second = vec![0u64; words];
            first[0] = 1;
            second[words - 1] = 1 << 63;
            let silent = |data: &[u64]| data.iter().map(|word| !word).collect::<Vec<u64>>();
            let stream = |data: Vec<u64>| Bitstream::from_words(data, words * 64);
            let (once, never) = (stream(silent(&first)), stream(silent(&second)));
            let (first, second) = (stream(first), stream(second));
            assert_eq!(scc(&first, &second), -1.0);
            assert_eq!(scc(&once, &never), -1.0);
            assert_eq!(scc(&first, &first), 1.0);
        }
    }

    #[test]
    fn scc_follows_the_counted_shares() {
        // 16 and 12 of 32 bits: 8 in common are 1/16 above their product, of 3/16 at most.
        let shares = |a: u64, b: u64| {
            scc(
                &Bitstream::from_words(vec![a], 32),
                &Bitstream::from_words(vec![b], 32),
            )
        };
        assert_eq!(shares(0x0000_FFFF, 0x000F_FF00), 1.0 / 3.0);
        assert_eq!(shares(0x0000_FFFF, 0x00FF_F000), -1.0 / 3.0);
        assert_eq!(shares(0x00FF_FFFF, 0xFFFF_FF00), -1.0);
        assert_eq!(shares(0x0000_FFFF, 0x00FF_00FF), 0.0);
        assert_eq!(scc(&Bitstream::zeros(0), &Bitstream::zeros(0)), 0.0);
    }

    #[test]
    fn scc_uncorrelated_streams() {
        // All zeros → SCC = 0 (no information)
        let a = Bitstream::zeros(256);
        let b = Bitstream::zeros(256);
        assert!((scc(&a, &b)).abs() < 1e-6);
    }

    #[test]
    fn lfsr_nonzero_period() {
        let mut lfsr = Lfsr16::new(0xACE1);
        let initial = lfsr.reg;
        let mut seen_initial = false;
        for _ in 0..65535 {
            lfsr.step();
            if lfsr.reg == initial {
                seen_initial = true;
                break;
            }
        }
        assert!(
            seen_initial,
            "LFSR should return to initial state within 65535 steps"
        );
    }

    #[test]
    fn lfsr_encode_probability() {
        let mut lfsr = Lfsr16::new(0xACE1);
        // threshold = 32768 ≈ 0.5 probability
        let bs = lfsr.encode(32768, 10000);
        let p = bs.probability();
        assert!(
            (p - 0.5).abs() < 0.02,
            "LFSR encoding at threshold=32768 should produce ~0.5, got {p}"
        );
    }

    #[test]
    fn cordiv_follows_the_contract_table() {
        // Every (previous output, X, Y) combination once, the package's CORDIV
        // contract (`sc_divide`, `hdl/sc_cordiv.v`, the engine's `cordiv`).
        // Bit 2 (X=1, Y=0 after an output of 0) is where a divider that copies
        // X only when Y=1 differs: it would hold 0.
        let x = pack(&[0, 0, 1, 0, 1, 1, 0, 1]);
        let y = pack(&[0, 1, 0, 0, 1, 0, 1, 1]);
        let expected = pack(&[0, 0, 1, 1, 1, 1, 0, 1]);
        let out = cordiv(&x, &y);
        assert_eq!(out.length, expected.length);
        assert_eq!(out.data, expected.data);
    }

    #[test]
    fn cordiv_convergence() {
        // CORDIV needs correlated inputs from one shared sequence whose
        // successive values are independent, so that every 1 of X falls on a
        // 1 of Y and P(out) converges to P(X)/P(Y). One LFSR read once every
        // 16 steps gives such a sequence.
        let len = 32768;
        let tx = (0.3 * 65535.0) as u16;
        let ty = (0.6 * 65535.0) as u16;
        let mut lfsr = Lfsr16::new(0x1234);
        let mut xs = Vec::with_capacity(len);
        let mut ys = Vec::with_capacity(len);
        for _ in 0..len {
            for _ in 0..16 {
                lfsr.step();
            }
            xs.push(u8::from(lfsr.reg < tx));
            ys.push(u8::from(lfsr.reg < ty));
        }
        let (x, y) = (pack(&xs), pack(&ys));
        let (px, py) = (x.probability(), y.probability());
        let p = cordiv(&x, &y).probability();
        assert!(
            (p - px / py).abs() < 0.02,
            "shared sequence: CORDIV gave {p}, quotient {}",
            px / py
        );
    }

    #[test]
    fn cordiv_on_one_lfsr_read_every_clock_returns_the_numerator() {
        // Each LFSR state is the previous one shifted by one bit, so successive
        // values are not independent. With 2 P(X) <= P(Y) the output equals X
        // bit for bit instead of the quotient (docs/hardware/sc_cordiv.md).
        let len = 32768;
        let x = Lfsr16::new(0x1234).encode((0.3 * 65535.0) as u16, len);
        let y = Lfsr16::new(0x1234).encode((0.6 * 65535.0) as u16, len);
        let out = cordiv(&x, &y);
        assert_eq!(out.data, x.data);
        assert!((x.probability() / y.probability() - out.probability()).abs() > 0.15);
    }

    #[test]
    fn hamming_distance_identical() {
        let a = pack(&[1, 0, 1, 1]);
        assert!((a.hamming_distance(&a)).abs() < 1e-10);
    }

    #[test]
    fn hamming_distance_opposite() {
        let a = pack(&[1, 0, 1, 0]);
        let b = pack(&[0, 1, 0, 1]);
        assert!((a.hamming_distance(&b) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn hamming_distance_empty_is_zero() {
        let empty = Bitstream::zeros(0);
        assert_eq!(empty.hamming_distance(&empty), 0.0);
    }

    #[test]
    fn from_words_masks_trailing_bits_and_truncates_excess_words() {
        let bs = Bitstream::from_words(vec![0xFFFF_FFFF_FFFF_FF0F, 0xFFFF_FFFF_FFFF_FFFF], 8);
        assert_eq!(bs.data, vec![0x0F]);
        assert_eq!(bs.popcount(), 4);
        assert!((bs.probability() - 0.5).abs() < 1e-12);
        assert!((scc(&bs, &bs) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn try_from_words_rejects_insufficient_words() {
        assert!(Bitstream::try_from_words(vec![1], 65).is_none());
        let empty = Bitstream::try_from_words(vec![0xDEAD_BEEF], 0).expect("zero length is valid");
        assert!(empty.data.is_empty());
        assert_eq!(empty.length, 0);
    }

    #[test]
    fn lfsr_try_new_rejects_zero_seed() {
        assert!(Lfsr16::try_new(0).is_none());
        assert_eq!(Lfsr16::try_new(0xACE1).expect("non-zero seed").reg, 0xACE1);
    }
}
