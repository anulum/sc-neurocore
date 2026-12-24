// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Python edge stream and packed weight compatibility

//! Read the packed masks exported by Python's `sc_neurocore.edge`.
//! Use this module explicitly. The native Q8.8 format in [`crate::weights`]
//! shares the magic number but uses a different header and payload.

use crate::weights::WEIGHT_MAGIC;

/// Python edge encoder. Unlike [`crate::lfsr::Lfsr16`], it shifts right
/// and compares the state after the step.
pub struct Lfsr16(u16);

impl Lfsr16 {
    /// Select the Python default seed for zero.
    pub const fn new(seed: u16) -> Self {
        Self(if seed == 0 { 0xace1 } else { seed })
    }

    /// Advance one clock and return the state used for comparison.
    pub fn step(&mut self) -> u16 {
        let r = self.0;
        let feedback = (r ^ (r >> 2) ^ (r >> 3) ^ (r >> 5)) & 1;
        self.0 = (r >> 1) | (feedback << 15);
        self.0
    }

    /// Pack exactly `length` comparisons, least significant bit first.
    /// Return the written prefix with zero padding, leaving any spare words alone.
    /// An undersized output returns `None` without advancing or writing.
    pub fn encode_into<'a>(
        &mut self,
        threshold: u16,
        length: usize,
        out: &'a mut [u32],
    ) -> Option<&'a [u32]> {
        let words = out.get_mut(..length.div_ceil(32))?;
        words.fill(0);
        for i in 0..length {
            if self.step() < threshold {
                words[i / 32] |= 1 << (i % 32);
            }
        }
        Some(words)
    }
}

/// A single borrowed layer of packed binary masks, in output row order.
pub struct PackedLayer<'a> {
    /// Number of input bits per row, before padding.
    pub inputs: u32,
    /// Number of output rows.
    pub outputs: u32,
    /// Unsigned spike threshold.
    pub threshold: u32,
    stride: usize,
    masks: &'a [u8],
}

impl PackedLayer<'_> {
    /// Read a row as little-endian words, preserving all padding bits.
    pub fn row(&self, index: usize) -> Option<impl Iterator<Item = u32> + '_> {
        let stride = self.stride;
        let start = index.checked_mul(stride)?;
        let row = self.masks.get(start..)?.get(..stride)?;
        Some(
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|&w| u32::from_le_bytes(w)),
        )
    }
}

/// Consume one little-endian field without requiring aligned storage.
fn field(data: &mut &[u8]) -> Option<u32> {
    let (head, rest) = data.split_first_chunk::<4>()?;
    *data = rest;
    Some(u32::from_le_bytes(*head))
}

/// Read one layer and advance past its complete matrix.
fn layer<'a>(data: &mut &'a [u8]) -> Option<PackedLayer<'a>> {
    let inputs = field(data)?;
    let outputs = field(data)?;
    let threshold = field(data)?;
    if field(data)? != 0 || inputs == 0 || outputs == 0 {
        return None;
    }
    let stride = usize::try_from(inputs.div_ceil(32)).ok()?.checked_mul(4)?;
    let size = stride.checked_mul(usize::try_from(outputs).ok()?)?;
    let (masks, rest) = data.split_at_checked(size)?;
    *data = rest;
    Some(PackedLayer {
        inputs,
        outputs,
        threshold,
        stride,
        masks,
    })
}

/// Validate a complete version-one Python edge blob before yielding any layer.
///
/// Accept unaligned flash data and empty networks. Reject nonzero flags or
/// reserved fields, zero dimensions, overflows, truncation and trailing bytes.
/// This checks the wire layout only. Callers must check network topology and
/// device capacity separately.
pub fn packed_layers(mut data: &[u8]) -> Option<impl Iterator<Item = PackedLayer<'_>>> {
    if field(&mut data)? != WEIGHT_MAGIC || field(&mut data)? != 1 {
        return None;
    }
    let count = field(&mut data)?;
    if field(&mut data)? != 0 {
        return None;
    }
    let mut check = data;
    for _ in 0..count {
        layer(&mut check)?;
    }
    if !check.is_empty() {
        return None;
    }
    Some(core::iter::from_fn(move || layer(&mut data)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_retains_state_and_spare_words() {
        let mut rng = Lfsr16::new(0);
        let mut buf = [u32::MAX; 2];
        assert_eq!(rng.encode_into(1, 65, &mut buf), None);
        assert_eq!(rng.encode_into(0, 0, &mut buf), Some(&[][..]));
        assert_eq!(buf, [u32::MAX; 2]);
        assert_eq!(rng.step(), 0x5670);
        assert_eq!(rng.encode_into(0, 32, &mut buf), Some(&[0][..]));
        assert_eq!(buf[1], u32::MAX);
        let mut equal = Lfsr16::new(0xace1);
        assert_eq!(equal.encode_into(0x5670, 1, &mut buf), Some(&[0][..]));
        let mut above = Lfsr16::new(0xace1);
        assert_eq!(above.encode_into(0x5671, 1, &mut buf), Some(&[1][..]));
    }

    #[test]
    fn reads_all_layers_and_rejects_incomplete_blobs() {
        let fields = [
            WEIGHT_MAGIC,
            1,
            2,
            0,
            33,
            1,
            512,
            0,
            0x8000_0001,
            0xffff_ffff,
            1,
            2,
            8,
            0,
            1,
            0,
        ];
        let mut bytes: Vec<_> = fields.into_iter().flat_map(u32::to_le_bytes).collect();
        for end in 0..bytes.len() {
            assert!(packed_layers(&bytes[..end]).is_none());
        }
        let layers: Vec<_> = packed_layers(&bytes).unwrap().collect();
        assert_eq!(layers.len(), 2);
        assert_eq!(layers[0].row(0).unwrap().collect::<Vec<_>>(), fields[8..10]);
        assert!(layers[0].row(1).is_none());
        assert!(layers[0].row(usize::MAX).is_none());
        assert_eq!(layers[1].row(1).unwrap().next(), Some(0));
        assert_eq!(layers[1].threshold, 8);
        bytes.push(0);
        assert!(packed_layers(&bytes).is_none());
    }

    #[test]
    fn validates_headers_and_dimensions_before_iteration() {
        let mut words = [WEIGHT_MAGIC, 1, 1, 0, 1, 1, 0, 0, 1];
        for (index, value) in [
            (0, 0),
            (1, 0),
            (1, 0x10001),
            (2, u32::MAX),
            (3, 1),
            (4, 0),
            (5, 0),
            (7, 1),
        ] {
            let mut invalid = words;
            invalid[index] = value;
            let bytes: Vec<_> = invalid.into_iter().flat_map(u32::to_le_bytes).collect();
            assert!(packed_layers(&bytes).is_none());
        }
        words[2] = 0;
        let empty: Vec<_> = words[..4]
            .iter()
            .copied()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(packed_layers(&empty).unwrap().count(), 0);
    }
}
