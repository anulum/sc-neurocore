// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Core Engine FFI Surface
// Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)

//! # Core Engine
//!
//! C-FFI surface exposing stochastic computing arithmetic to Python and Go
//! consumers. All operations work on packed `u64` bitstream slices, matching
//! the `engine::BitStreamTensor` memory layout.

pub mod bitstream;

use std::slice;

use bitstream::{Bitstream, Lfsr16};

/// Maximum slice length in `u64` words that can safely form a Rust slice without
/// exceeding `isize::MAX` bytes.
const MAX_FFI_WORDS: usize = (isize::MAX as usize) / std::mem::size_of::<u64>();

/// Convert an owned `Vec<u64>` into a raw `(ptr, word_count)` pair releasable
/// via [`bitstream_free`], returning `(null, 0)` for empty buffers.
fn boxed_slice_into_raw_parts(data: Vec<u64>) -> (*mut u64, usize) {
    if data.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let boxed = data.into_boxed_slice();
    let words = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u64;
    (ptr, words)
}

// ---------------------------------------------------------------------------
// Scalar SC arithmetic (C-FFI)
// ---------------------------------------------------------------------------

/// SC multiplication: bitwise AND of two packed u32 words.
#[no_mangle]
pub extern "C" fn sc_multiply(a: u32, b: u32) -> u32 {
    a & b
}

/// SC scaled addition (MUX): out = (a & sel) | (b & !sel).
#[no_mangle]
pub extern "C" fn sc_mux(a: u32, b: u32, sel: u32) -> u32 {
    (a & sel) | (b & !sel)
}

/// Population count of a u32 word.
#[no_mangle]
pub extern "C" fn sc_popcount(a: u32) -> u32 {
    a.count_ones()
}

/// Population count of a u64 word.
#[no_mangle]
pub extern "C" fn sc_popcount64(a: u64) -> u32 {
    a.count_ones()
}

/// SC saturating subtraction: a AND NOT(b).
#[no_mangle]
pub extern "C" fn sc_saturating_sub(a: u32, b: u32) -> u32 {
    a & !b
}

// ---------------------------------------------------------------------------
// Packed bitstream operations (C-FFI, operates on u64 arrays)
// ---------------------------------------------------------------------------

/// Bitwise AND of two packed u64 arrays into `out`. All arrays must have
/// `word_count` elements. Caller owns all memory.
///
/// # Safety
/// When `word_count > 0`, pointers must be non-null, properly aligned, and valid
/// for `word_count` elements. Null pointers or `word_count == 0` return without
/// writing. `out_ptr` may alias `a_ptr` or `b_ptr`.
#[no_mangle]
pub unsafe extern "C" fn sc_and_packed(
    a_ptr: *const u64,
    b_ptr: *const u64,
    out_ptr: *mut u64,
    word_count: usize,
) {
    if word_count == 0
        || word_count > MAX_FFI_WORDS
        || a_ptr.is_null()
        || b_ptr.is_null()
        || out_ptr.is_null()
    {
        return;
    }
    for i in 0..word_count {
        unsafe {
            let av = *a_ptr.add(i);
            let bv = *b_ptr.add(i);
            *out_ptr.add(i) = av & bv;
        }
    }
}

/// Bitwise MUX of two packed u64 arrays using a select bitstream.
///
/// # Safety
/// When `word_count > 0`, all pointers must be non-null, properly aligned, and
/// valid for `word_count` elements. Null pointers or `word_count == 0` return
/// without writing. `out_ptr` may alias any input pointer.
#[no_mangle]
pub unsafe extern "C" fn sc_mux_packed(
    a_ptr: *const u64,
    b_ptr: *const u64,
    sel_ptr: *const u64,
    out_ptr: *mut u64,
    word_count: usize,
) {
    if word_count == 0
        || word_count > MAX_FFI_WORDS
        || a_ptr.is_null()
        || b_ptr.is_null()
        || sel_ptr.is_null()
        || out_ptr.is_null()
    {
        return;
    }
    for i in 0..word_count {
        unsafe {
            let av = *a_ptr.add(i);
            let bv = *b_ptr.add(i);
            let sv = *sel_ptr.add(i);
            *out_ptr.add(i) = (av & sv) | (bv & !sv);
        }
    }
}

/// Population count over a packed u64 array.
///
/// # Safety
/// When `word_count > 0`, `data_ptr` must be non-null and valid for
/// `word_count` elements. Returns `0` for null pointers or `word_count == 0`.
#[no_mangle]
pub unsafe extern "C" fn sc_popcount_packed(data_ptr: *const u64, word_count: usize) -> u64 {
    if word_count == 0 || word_count > MAX_FFI_WORDS || data_ptr.is_null() {
        return 0;
    }
    let data = unsafe { slice::from_raw_parts(data_ptr, word_count) };
    data.iter().map(|w| w.count_ones() as u64).sum()
}

/// Compute SCC between two packed bitstream arrays.
///
/// Returns `0.0` when `bit_length == 0`, and `NaN` if a required pointer is
/// null or `bit_length > word_count * 64`. Trailing bits beyond `bit_length`
/// are masked before computing SCC.
///
/// # Safety
/// Both pointers must be valid for `word_count` elements when `bit_length > 0`.
#[no_mangle]
pub unsafe extern "C" fn sc_scc_packed(
    a_ptr: *const u64,
    b_ptr: *const u64,
    word_count: usize,
    bit_length: usize,
) -> f64 {
    if bit_length == 0 {
        return 0.0;
    }
    if word_count == 0
        || word_count > MAX_FFI_WORDS
        || a_ptr.is_null()
        || b_ptr.is_null()
        || bit_length > word_count.saturating_mul(64)
    {
        return f64::NAN;
    }
    let a_data = unsafe { slice::from_raw_parts(a_ptr, word_count) }.to_vec();
    let b_data = unsafe { slice::from_raw_parts(b_ptr, word_count) }.to_vec();
    let (Some(a), Some(b)) = (
        Bitstream::try_from_words(a_data, bit_length),
        Bitstream::try_from_words(b_data, bit_length),
    ) else {
        return f64::NAN;
    };
    bitstream::scc(&a, &b)
}

// ---------------------------------------------------------------------------
// LFSR encoding (C-FFI)
// ---------------------------------------------------------------------------

/// Create an LFSR encoder instance. Returns an opaque pointer, or null if
/// `seed == 0`. Caller must free non-null handles with `lfsr_destroy`.
#[no_mangle]
pub extern "C" fn lfsr_create(seed: u16) -> *mut Lfsr16 {
    match Lfsr16::try_new(seed) {
        Some(lfsr) => Box::into_raw(Box::new(lfsr)),
        None => std::ptr::null_mut(),
    }
}

/// Advance the LFSR one step. Returns new register value.
///
/// # Safety
/// `ptr` must have been returned by `lfsr_create` and not yet destroyed.
#[no_mangle]
pub unsafe extern "C" fn lfsr_step(ptr: *mut Lfsr16) -> u16 {
    if ptr.is_null() {
        return 0;
    }
    let lfsr = unsafe { &mut *ptr };
    lfsr.step()
}

/// Encode a bitstream. Allocates a new array; caller must free with `bitstream_free`.
/// Returns the packed u64 data via `out_ptr` and word count via `out_words`.
/// Writes `(null, 0)` on null handle, zero length, or invalid word count.
///
/// # Safety
/// `lfsr_ptr` must be valid if non-null. `out_ptr` and `out_words` must be
/// valid writable pointers if non-null.
#[no_mangle]
pub unsafe extern "C" fn lfsr_encode(
    lfsr_ptr: *mut Lfsr16,
    threshold: u16,
    length: usize,
    out_ptr: *mut *mut u64,
    out_words: *mut usize,
) {
    if out_ptr.is_null() || out_words.is_null() {
        return;
    }
    unsafe {
        *out_ptr = std::ptr::null_mut();
        *out_words = 0;
    }
    if lfsr_ptr.is_null() || length == 0 || length.div_ceil(64) > MAX_FFI_WORDS {
        return;
    }
    let lfsr = unsafe { &mut *lfsr_ptr };
    let bs = lfsr.encode(threshold, length);
    let (ptr, words) = boxed_slice_into_raw_parts(bs.data);
    unsafe {
        *out_ptr = ptr;
        *out_words = words;
    }
}

/// Free a bitstream data array returned by `lfsr_encode` or `sc_cordiv_packed`.
///
/// # Safety
/// `ptr` and `word_count` must match a previous allocation from this library,
/// or `ptr` may be null / `word_count == 0` (no-op).
#[no_mangle]
pub unsafe extern "C" fn bitstream_free(ptr: *mut u64, word_count: usize) {
    if !ptr.is_null() && word_count > 0 && word_count <= MAX_FFI_WORDS {
        let _ = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, word_count)) };
    }
}

/// Destroy an LFSR instance.
///
/// # Safety
/// `ptr` must have been returned by `lfsr_create`.
#[no_mangle]
pub unsafe extern "C" fn lfsr_destroy(ptr: *mut Lfsr16) {
    if !ptr.is_null() {
        let _ = unsafe { Box::from_raw(ptr) };
    }
}

// ---------------------------------------------------------------------------
// CORDIV (C-FFI)
// ---------------------------------------------------------------------------

/// Perform CORDIV stochastic division on packed bitstreams.
/// Allocates result; caller frees with `bitstream_free`.
/// Writes `(null, 0)` on null input/output, empty length, or
/// `bit_length > word_count * 64`.
///
/// # Safety
/// `x_ptr` and `y_ptr` must be valid for `word_count` elements when non-empty.
/// `out_ptr` and `out_words` must be valid writable pointers if non-null.
#[no_mangle]
pub unsafe extern "C" fn sc_cordiv_packed(
    x_ptr: *const u64,
    y_ptr: *const u64,
    word_count: usize,
    bit_length: usize,
    out_ptr: *mut *mut u64,
    out_words: *mut usize,
) {
    if out_ptr.is_null() || out_words.is_null() {
        return;
    }
    unsafe {
        *out_ptr = std::ptr::null_mut();
        *out_words = 0;
    }
    if word_count == 0
        || bit_length == 0
        || word_count > MAX_FFI_WORDS
        || x_ptr.is_null()
        || y_ptr.is_null()
        || bit_length > word_count.saturating_mul(64)
    {
        return;
    }
    let x_data = unsafe { slice::from_raw_parts(x_ptr, word_count) }.to_vec();
    let y_data = unsafe { slice::from_raw_parts(y_ptr, word_count) }.to_vec();
    let (Some(x), Some(y)) = (
        Bitstream::try_from_words(x_data, bit_length),
        Bitstream::try_from_words(y_data, bit_length),
    ) else {
        return;
    };
    let result = bitstream::cordiv(&x, &y);
    let (ptr, words) = boxed_slice_into_raw_parts(result.data);
    unsafe {
        *out_ptr = ptr;
        *out_words = words;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_multiply() {
        assert_eq!(sc_multiply(0b1010, 0b1100), 0b1000);
    }

    #[test]
    fn scalar_mux() {
        assert_eq!(sc_mux(0xFF, 0x00, 0x0F), 0x0F);
        assert_eq!(sc_mux(0xFF, 0x00, 0xF0), 0xF0);
    }

    #[test]
    fn scalar_popcount() {
        assert_eq!(sc_popcount(0b1010_1010), 4);
        assert_eq!(sc_popcount64(0xFFFF_FFFF_FFFF_FFFF), 64);
    }

    #[test]
    fn scalar_saturating_sub() {
        assert_eq!(sc_saturating_sub(0b1110, 0b0110), 0b1000);
    }

    #[test]
    fn packed_and_roundtrip() {
        let a = [0xAAAA_AAAA_AAAA_AAAAu64];
        let b = [0x5555_5555_5555_5555u64];
        let mut out = [0u64];
        unsafe { sc_and_packed(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 1) };
        assert_eq!(out[0], 0);
    }

    #[test]
    fn packed_popcount() {
        let data = [u64::MAX, u64::MAX];
        let count = unsafe { sc_popcount_packed(data.as_ptr(), 2) };
        assert_eq!(count, 128);
    }

    #[test]
    fn lfsr_lifecycle() {
        let ptr = lfsr_create(0xACE1);
        assert!(!ptr.is_null());
        let val = unsafe { lfsr_step(ptr) };
        assert_ne!(val, 0);
        unsafe { lfsr_destroy(ptr) };
    }

    #[test]
    fn ffi_lfsr_create_zero_returns_null_without_panicking() {
        assert!(lfsr_create(0).is_null());
        assert_eq!(unsafe { lfsr_step(std::ptr::null_mut()) }, 0);
        unsafe { lfsr_destroy(std::ptr::null_mut()) };
    }

    #[test]
    fn ffi_null_zero_and_aliasing_guards() {
        unsafe {
            sc_and_packed(std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 0);
            sc_and_packed(std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 4);
            sc_mux_packed(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
            );
            sc_mux_packed(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                4,
            );
            assert_eq!(sc_popcount_packed(std::ptr::null(), 0), 0);
            assert_eq!(sc_popcount_packed(std::ptr::null(), 4), 0);
            bitstream_free(std::ptr::null_mut(), 0);
            bitstream_free(std::ptr::null_mut(), 16);

            // In-place aliasing in sc_and_packed and sc_mux_packed.
            let mut buf = [0xF0F0_F0F0_F0F0_F0F0u64, 0xAAAA_AAAA_AAAA_AAAAu64];
            let mask = [0x0F0F_FFFF_0000_FFFFu64, 0x5555_5555_FFFF_FFFFu64];
            sc_and_packed(buf.as_ptr(), mask.as_ptr(), buf.as_mut_ptr(), buf.len());
            assert_eq!(buf, [0x0000_F0F0_0000_F0F0u64, 0x0000_0000_AAAA_AAAAu64]);

            let sel = [0xFFFF_FFFF_0000_0000u64, 0x0000_0000_FFFF_FFFFu64];
            sc_mux_packed(
                buf.as_ptr(),
                mask.as_ptr(),
                sel.as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
            );
            assert_eq!(buf, [0x0000_F0F0_0000_FFFFu64, 0x5555_5555_AAAA_AAAAu64]);
        }
    }

    #[test]
    fn ffi_lfsr_encode_null_and_zero_length_safety() {
        unsafe {
            let lfsr = lfsr_create(0xACE1);
            // Null output pointers are a safe no-op.
            lfsr_encode(lfsr, 32768, 64, std::ptr::null_mut(), std::ptr::null_mut());

            // Zero length resets outputs to (null, 0).
            let mut out_ptr: *mut u64 = std::ptr::dangling_mut::<u64>();
            let mut out_words: usize = 7;
            lfsr_encode(lfsr, 32768, 0, &mut out_ptr, &mut out_words);
            assert!(out_ptr.is_null());
            assert_eq!(out_words, 0);

            // Null handle resets outputs to (null, 0).
            out_ptr = std::ptr::dangling_mut::<u64>();
            out_words = 7;
            lfsr_encode(
                std::ptr::null_mut(),
                32768,
                64,
                &mut out_ptr,
                &mut out_words,
            );
            assert!(out_ptr.is_null());
            assert_eq!(out_words, 0);

            // Valid encode + free roundtrip.
            lfsr_encode(lfsr, 32768, 130, &mut out_ptr, &mut out_words);
            assert!(!out_ptr.is_null());
            assert_eq!(out_words, 3);
            bitstream_free(out_ptr, out_words);
            lfsr_destroy(lfsr);
        }
    }

    #[test]
    fn ffi_scc_and_cordiv_enforce_bounds_and_mask_trailing_bits() {
        let dirty = [0xFFFF_FFFF_FFFF_FF0Fu64];
        let x = [0xFFFF_FFFF_FFFF_FFB4u64];
        let y = [0xFFFF_FFFF_FFFF_FFD2u64];
        unsafe {
            assert_eq!(sc_scc_packed(std::ptr::null(), std::ptr::null(), 0, 0), 0.0);
            assert!(sc_scc_packed(std::ptr::null(), dirty.as_ptr(), 1, 8).is_nan());
            assert!(sc_scc_packed(dirty.as_ptr(), dirty.as_ptr(), 1, 128).is_nan());
            assert!((sc_scc_packed(dirty.as_ptr(), dirty.as_ptr(), 1, 8) - 1.0).abs() < 1e-12);

            // Null out pointers are a safe no-op.
            sc_cordiv_packed(
                x.as_ptr(),
                y.as_ptr(),
                1,
                8,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );

            // Out-of-bounds bit_length resets outputs to (null, 0).
            let mut out_ptr: *mut u64 = std::ptr::dangling_mut::<u64>();
            let mut out_words: usize = 9;
            sc_cordiv_packed(x.as_ptr(), y.as_ptr(), 1, 128, &mut out_ptr, &mut out_words);
            assert!(out_ptr.is_null());
            assert_eq!(out_words, 0);

            // Valid CORDIV matches contract table and frees cleanly.
            sc_cordiv_packed(x.as_ptr(), y.as_ptr(), 1, 8, &mut out_ptr, &mut out_words);
            assert!(!out_ptr.is_null());
            assert_eq!(out_words, 1);
            assert_eq!(*out_ptr, 0xBCu64);
            bitstream_free(out_ptr, out_words);
        }
    }
}
