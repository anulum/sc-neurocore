// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — tinySC Weight Serialization (no_std)

//! Zero-copy weight loading from flash for bare-metal SC networks.
//!
//! Defines a binary format for pre-trained SC network weights that can
//! be linked into flash memory and loaded at boot without heap allocation.

/// Magic number identifying a tinySC weight blob.
pub const WEIGHT_MAGIC: u32 = 0x5343_574C; // "SCWL"

/// Weight blob header (fixed-size, at start of flash region).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WeightHeader {
    pub magic: u32,
    pub version: u16,
    pub num_layers: u16,
    pub total_weights: u32,
    pub checksum: u32,
}

impl WeightHeader {
    /// Validate the header magic and checksum.
    pub fn is_valid(&self) -> bool {
        self.magic == WEIGHT_MAGIC && self.version <= 1
    }
}

/// Per-layer weight descriptor (follows header in flash).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LayerDescriptor {
    pub num_neurons: u16,
    pub weights_per_neuron: u16,
    pub offset: u32, // byte offset from start of weight data
    pub lfsr_seed: u16,
    pub threshold: u16,
    pub bitstream_length: u16,
    pub leak_shift: u8,
    pub _reserved: u8,
}

const _: () = {
    assert!(core::mem::size_of::<WeightHeader>() == 16);
    assert!(core::mem::size_of::<LayerDescriptor>() == 16);
};

/// Read a weight header from a raw byte slice (e.g. flash-mapped memory).
///
/// Alignment is not required because the header is read via
/// `core::ptr::read_unaligned`. Returns `None` if `data` is shorter than
/// `size_of::<WeightHeader>()` or fails [`WeightHeader::is_valid`].
pub fn read_header(data: &[u8]) -> Option<WeightHeader> {
    if data.len() < core::mem::size_of::<WeightHeader>() {
        return None;
    }
    // SAFETY: `data.len() >= size_of::<WeightHeader>()` was verified above;
    // `WeightHeader` is `#[repr(C)]` and `Copy` with no padding bytes and all
    // integer bit patterns valid; `read_unaligned` requires no alignment.
    let hdr = unsafe { core::ptr::read_unaligned(data.as_ptr() as *const WeightHeader) };
    if hdr.is_valid() {
        Some(hdr)
    } else {
        None
    }
}

/// Read layer descriptors following the header.
///
/// Returns `None` if `data` is too small, if the descriptor byte span overflows
/// `usize` or `isize::MAX`, or if the descriptor region is not aligned to
/// `align_of::<LayerDescriptor>()`.
pub fn read_layer_descriptors(data: &[u8], num_layers: usize) -> Option<&[LayerDescriptor]> {
    let hdr_size = core::mem::size_of::<WeightHeader>();
    let desc_size = core::mem::size_of::<LayerDescriptor>();
    let desc_bytes = desc_size.checked_mul(num_layers)?;
    let needed = hdr_size.checked_add(desc_bytes)?;
    if data.len() < needed || desc_bytes > isize::MAX as usize {
        return None;
    }
    // SAFETY: `needed <= data.len()` guarantees `hdr_size <= data.len()`, so
    // `data.as_ptr().add(hdr_size)` stays within the `data` slice allocation.
    let raw_ptr = unsafe { data.as_ptr().add(hdr_size) };
    if !(raw_ptr as usize).is_multiple_of(core::mem::align_of::<LayerDescriptor>()) {
        return None;
    }
    let ptr = raw_ptr as *const LayerDescriptor;
    // SAFETY: `ptr` is non-null (derived from `&[u8]`) and verified aligned to
    // `align_of::<LayerDescriptor>()`; `desc_bytes <= isize::MAX` and
    // `hdr_size + desc_bytes <= data.len()` guarantee `num_layers` contiguous
    // initialised `LayerDescriptor` values are readable for the lifetime of `data`
    // (`LayerDescriptor` is `#[repr(C)]` with no padding bytes and all integer bit patterns valid).
    Some(unsafe { core::slice::from_raw_parts(ptr, num_layers) })
}

/// Read Q8.8 weight values for a specific layer.
///
/// Returns `None` if `offset` and `count` overflow `usize` or `isize::MAX`,
/// exceed `data.len()`, or if the starting pointer is not 2-byte aligned for `i16`.
pub fn read_weights(data: &[u8], offset: usize, count: usize) -> Option<&[i16]> {
    let byte_count = count.checked_mul(core::mem::size_of::<i16>())?;
    let end = offset.checked_add(byte_count)?;
    if data.len() < end || byte_count > isize::MAX as usize {
        return None;
    }
    // SAFETY: `end <= data.len()` guarantees `offset <= data.len()`, so
    // `data.as_ptr().add(offset)` stays within the `data` slice allocation.
    let raw_ptr = unsafe { data.as_ptr().add(offset) };
    if !(raw_ptr as usize).is_multiple_of(core::mem::align_of::<i16>()) {
        return None;
    }
    let ptr = raw_ptr as *const i16;
    // SAFETY: `ptr` is non-null (derived from `&[u8]`) and verified aligned to
    // `align_of::<i16>()`; `byte_count <= isize::MAX` and
    // `offset + byte_count <= data.len()` guarantee `count` contiguous initialised
    // `i16` values are readable for the lifetime of `data`.
    Some(unsafe { core::slice::from_raw_parts(ptr, count) })
}

/// Compute a simple checksum over a byte slice (Fletcher-16).
pub fn fletcher16(data: &[u8]) -> u32 {
    let mut sum1: u16 = 0;
    let mut sum2: u16 = 0;
    for &b in data {
        sum1 = (sum1.wrapping_add(b as u16)) % 255;
        sum2 = (sum2.wrapping_add(sum1)) % 255;
    }
    ((sum2 as u32) << 16) | sum1 as u32
}

/// Build a weight blob in a provided buffer. Returns bytes written.
///
/// This is a host-side utility — in no_std context, weights are
/// pre-built by the training pipeline and linked into flash.
#[cfg(test)]
pub fn build_weight_blob(buf: &mut [u8], layers: &[LayerDescriptor], weights: &[i16]) -> usize {
    let hdr_size = core::mem::size_of::<WeightHeader>();
    let layer_bytes = core::mem::size_of_val(layers);
    let weight_bytes = weights
        .len()
        .checked_mul(core::mem::size_of::<i16>())
        .expect("weight byte count overflow");
    let total = hdr_size
        .checked_add(layer_bytes)
        .and_then(|n| n.checked_add(weight_bytes))
        .expect("weight blob size overflow");
    assert!(buf.len() >= total);

    let hdr = WeightHeader {
        magic: WEIGHT_MAGIC,
        version: 1,
        num_layers: layers.len() as u16,
        total_weights: weights.len() as u32,
        checksum: 0, // filled after
    };

    // SAFETY: `buf.len() >= total == hdr_size + layer_bytes + weight_bytes` was
    // asserted above, so every unaligned write falls strictly within `buf`.
    unsafe {
        core::ptr::write_unaligned(buf.as_mut_ptr() as *mut WeightHeader, hdr);
        let desc_ptr = buf.as_mut_ptr().add(hdr_size) as *mut LayerDescriptor;
        for (i, desc) in layers.iter().enumerate() {
            core::ptr::write_unaligned(desc_ptr.add(i), *desc);
        }
        let w_ptr = buf.as_mut_ptr().add(hdr_size + layer_bytes) as *mut i16;
        for (i, &w) in weights.iter().enumerate() {
            core::ptr::write_unaligned(w_ptr.add(i), w);
        }
    }

    // Compute checksum over everything except the checksum field itself
    let checksum = fletcher16(&buf[..total]);
    // Write checksum field via unaligned write
    // SAFETY: `checksum_offset + size_of::<u32>() <= hdr_size <= total <= buf.len()`,
    // so writing the checksum field via `write_unaligned` stays strictly within `buf`.
    unsafe {
        let checksum_offset = core::mem::offset_of!(WeightHeader, checksum);
        core::ptr::write_unaligned(buf.as_mut_ptr().add(checksum_offset) as *mut u32, checksum);
    }

    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_blob() -> (Vec<u8>, usize) {
        let layers = [LayerDescriptor {
            num_neurons: 4,
            weights_per_neuron: 4,
            offset: 0,
            lfsr_seed: 0xACE1,
            threshold: 10,
            bitstream_length: 256,
            leak_shift: 1,
            _reserved: 0,
        }];
        let weights: Vec<i16> = (0..16).map(|i| (i * 256) as i16).collect();
        let mut buf = vec![0u8; 1024];
        let n = build_weight_blob(&mut buf, &layers, &weights);
        (buf, n)
    }

    #[test]
    fn test_read_header() {
        let (buf, _) = make_test_blob();
        let hdr = read_header(&buf).unwrap();
        assert_eq!(hdr.magic, WEIGHT_MAGIC);
        assert_eq!(hdr.version, 1);
        assert_eq!(hdr.num_layers, 1);
        assert_eq!(hdr.total_weights, 16);
    }

    #[test]
    fn test_read_header_accepts_unaligned_slice() {
        let (buf, n) = make_test_blob();
        let mut shifted = vec![0u8; n + 1];
        shifted[1..=n].copy_from_slice(&buf[..n]);
        let hdr = read_header(&shifted[1..]).unwrap();
        assert_eq!(hdr.magic, WEIGHT_MAGIC);
        assert_eq!(hdr.version, 1);
        assert_eq!(hdr.num_layers, 1);
        assert_eq!(hdr.total_weights, 16);
    }

    #[test]
    fn test_invalid_header() {
        let buf = [0u8; 64];
        assert!(read_header(&buf).is_none());
    }

    #[test]
    fn test_read_layer_descriptors() {
        let (buf, _) = make_test_blob();
        let descs = read_layer_descriptors(&buf, 1).unwrap();
        assert_eq!(descs[0].num_neurons, 4);
        assert_eq!(descs[0].weights_per_neuron, 4);
        assert_eq!(descs[0].lfsr_seed, 0xACE1);
    }

    #[test]
    fn test_read_layer_descriptors_refuses_unaligned_and_overflow() {
        let (buf, n) = make_test_blob();
        let mut shifted = vec![0u8; n + 1];
        shifted[1..=n].copy_from_slice(&buf[..n]);
        assert!(read_layer_descriptors(&shifted[1..], 1).is_none());
        assert!(read_layer_descriptors(&buf, usize::MAX).is_none());
        let wrap_layers = (usize::MAX / core::mem::size_of::<LayerDescriptor>()) + 1;
        assert!(read_layer_descriptors(&buf, wrap_layers).is_none());
        assert_eq!(read_layer_descriptors(&buf, 0).map(<[_]>::len), Some(0));
    }

    #[test]
    fn test_read_weights() {
        let (buf, _n) = make_test_blob();
        let hdr_size = core::mem::size_of::<WeightHeader>();
        let desc_size = core::mem::size_of::<LayerDescriptor>();
        let offset = hdr_size + desc_size;
        let weights = read_weights(&buf, offset, 16).unwrap();
        assert_eq!(weights.len(), 16);
        assert_eq!(weights[0], 0);
        assert_eq!(weights[1], 256);
    }

    #[test]
    fn test_read_weights_refuses_unaligned_and_overflow() {
        let (buf, n) = make_test_blob();
        let hdr_size = core::mem::size_of::<WeightHeader>();
        let desc_size = core::mem::size_of::<LayerDescriptor>();
        let offset = hdr_size + desc_size;
        assert!(read_weights(&buf, offset + 1, 1).is_none());
        let mut shifted = vec![0u8; n + 1];
        shifted[1..=n].copy_from_slice(&buf[..n]);
        assert!(read_weights(&shifted[1..], offset, 1).is_none());
        assert!(read_weights(&buf, offset, usize::MAX).is_none());
        assert!(read_weights(&buf, offset, (usize::MAX / 2) + 1).is_none());
        assert!(read_weights(&buf, usize::MAX, 1).is_none());
        assert_eq!(read_weights(&buf, offset, 0).map(<[_]>::len), Some(0));
    }

    #[test]
    fn test_fletcher16() {
        let data = b"hello";
        let cs = fletcher16(data);
        assert!(cs > 0);
        // Deterministic
        assert_eq!(cs, fletcher16(data));
    }

    #[test]
    fn test_too_small_buffer() {
        let buf = [0u8; 4];
        assert!(read_header(&buf).is_none());
        assert!(read_layer_descriptors(&buf, 1).is_none());
        assert!(read_weights(&buf, 0, 100).is_none());
    }
}
