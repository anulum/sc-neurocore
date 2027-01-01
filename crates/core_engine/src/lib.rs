// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Core Engine FFI Surface
// Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)

//! # Core Engine
//!
//! C-FFI surface exposing stochastic computing arithmetic to Python and Go
//! consumers. All operations work on packed `u64` bitstream slices, matching
//! the `engine::BitStreamTensor` memory layout.
//!
//! An exported function without a value answers with a status ([`STATUS_DONE`] and the others). Nothing
//! here can panic for arguments that pass the checks; memory that the system refuses is a status too.

pub mod bitstream;
#[cfg(any(test, kani))]
mod proofs;

use std::slice;

use bitstream::{Bitstream, Lfsr16};

/// Maximum slice length in `u64` words that can safely form a Rust slice without
/// exceeding `isize::MAX` bytes.
const MAX_FFI_WORDS: usize = (isize::MAX as usize) / std::mem::size_of::<u64>();

/// The call did its work. An empty array and a null pointer to release count as done too.
pub const STATUS_DONE: u32 = 0;

/// An argument was refused, and nothing was written besides the empty result of a call that
/// allocates one.
pub const STATUS_REFUSED: u32 = 1;

/// The system refused the memory for the result.
pub const STATUS_UNAVAILABLE: u32 = 3;

/// Return the version of the C interface.
///
/// Since version 2 a function without a value answers with one of the status codes. A library without
/// this function speaks version 1, whose functions answered nothing.
#[no_mangle]
pub extern "C" fn core_engine_abi_version() -> u32 {
    2
}

/// Copy words into a vector of their own, or return `None` if the memory is refused.
fn copied(words: &[u64]) -> Option<Vec<u64>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(words.len()).ok()?;
    copy.extend_from_slice(words);
    Some(copy)
}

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
/// for `word_count` elements. A null or misaligned pointer is refused without
/// writing. `out_ptr` may alias `a_ptr` or `b_ptr`.
#[no_mangle]
pub unsafe extern "C" fn sc_and_packed(
    a_ptr: *const u64,
    b_ptr: *const u64,
    out_ptr: *mut u64,
    word_count: usize,
) -> u32 {
    if word_count == 0 {
        return STATUS_DONE;
    }
    if word_count > MAX_FFI_WORDS
        || a_ptr.is_null()
        || b_ptr.is_null()
        || out_ptr.is_null()
        || !a_ptr.is_aligned()
        || !b_ptr.is_aligned()
        || !out_ptr.is_aligned()
    {
        return STATUS_REFUSED;
    }
    for i in 0..word_count {
        // SAFETY: All three pointers are non-null, aligned to `u64`, and valid for
        // `word_count <= MAX_FFI_WORDS` elements per the FFI safety contract; raw
        // elementwise reads/writes permit `out_ptr` to alias `a_ptr` or `b_ptr`.
        unsafe {
            let av = *a_ptr.add(i);
            let bv = *b_ptr.add(i);
            *out_ptr.add(i) = av & bv;
        }
    }
    STATUS_DONE
}

/// Bitwise MUX of two packed u64 arrays using a select bitstream.
///
/// # Safety
/// When `word_count > 0`, all pointers must be non-null, properly aligned, and
/// valid for `word_count` elements. A null or misaligned pointer is refused
/// without writing. `out_ptr` may alias any input pointer.
#[no_mangle]
pub unsafe extern "C" fn sc_mux_packed(
    a_ptr: *const u64,
    b_ptr: *const u64,
    sel_ptr: *const u64,
    out_ptr: *mut u64,
    word_count: usize,
) -> u32 {
    if word_count == 0 {
        return STATUS_DONE;
    }
    if word_count > MAX_FFI_WORDS
        || a_ptr.is_null()
        || b_ptr.is_null()
        || sel_ptr.is_null()
        || out_ptr.is_null()
        || !a_ptr.is_aligned()
        || !b_ptr.is_aligned()
        || !sel_ptr.is_aligned()
        || !out_ptr.is_aligned()
    {
        return STATUS_REFUSED;
    }
    for i in 0..word_count {
        // SAFETY: All four pointers are non-null, aligned to `u64`, and valid for
        // `word_count <= MAX_FFI_WORDS` elements per the FFI safety contract; raw
        // elementwise reads/writes permit `out_ptr` to alias any input pointer.
        unsafe {
            let av = *a_ptr.add(i);
            let bv = *b_ptr.add(i);
            let sv = *sel_ptr.add(i);
            *out_ptr.add(i) = (av & sv) | (bv & !sv);
        }
    }
    STATUS_DONE
}

/// Population count over a packed u64 array.
///
/// # Safety
/// When `word_count > 0`, `data_ptr` must be non-null and valid for
/// `word_count` elements. Returns `0` for null pointers or `word_count == 0`.
#[no_mangle]
pub unsafe extern "C" fn sc_popcount_packed(data_ptr: *const u64, word_count: usize) -> u64 {
    if word_count == 0 || word_count > MAX_FFI_WORDS || data_ptr.is_null() || !data_ptr.is_aligned()
    {
        return 0;
    }
    // SAFETY: `data_ptr` is non-null, aligned to `u64`, and valid for `word_count`
    // readable elements with total size <= `isize::MAX` per the FFI contract.
    let data = unsafe { slice::from_raw_parts(data_ptr, word_count) };
    data.iter().map(|w| w.count_ones() as u64).sum()
}

/// Compute SCC between two packed bitstream arrays.
///
/// Returns `0.0` when `bit_length == 0`, and `NaN` if a required pointer is
/// null, `bit_length > word_count * 64`, or the memory for a copy is refused. Trailing bits beyond `bit_length`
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
        || !a_ptr.is_aligned()
        || !b_ptr.is_aligned()
        || bit_length > word_count.saturating_mul(64)
    {
        return f64::NAN;
    }
    // SAFETY: `a_ptr` is non-null, aligned to `u64`, and valid for `word_count`
    // readable elements with byte size <= `isize::MAX` per the FFI contract.
    let a_data = copied(unsafe { slice::from_raw_parts(a_ptr, word_count) });
    // SAFETY: `b_ptr` is non-null, aligned to `u64`, and valid for `word_count`
    // readable elements with byte size <= `isize::MAX` per the FFI contract.
    let b_data = copied(unsafe { slice::from_raw_parts(b_ptr, word_count) });
    let (Some(a), Some(b)) = (
        a_data.and_then(|data| Bitstream::try_from_words(data, bit_length)),
        b_data.and_then(|data| Bitstream::try_from_words(data, bit_length)),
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
    if ptr.is_null() || !ptr.is_aligned() {
        return 0;
    }
    // SAFETY: `ptr` is non-null, aligned to `Lfsr16`, and exclusively owned by the
    // caller per `lfsr_create` / `lfsr_step` FFI safety contract.
    let lfsr = unsafe { &mut *ptr };
    lfsr.step()
}

/// Encode a bitstream. Allocates a new array; caller must free with `bitstream_free`.
/// Returns the packed u64 data via `out_ptr` and word count via `out_words`.
/// Writes `(null, 0)` for a zero length, a refused handle or length, and refused memory.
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
) -> u32 {
    if out_ptr.is_null() || out_words.is_null() || !out_ptr.is_aligned() || !out_words.is_aligned()
    {
        return STATUS_REFUSED;
    }
    // SAFETY: `out_ptr` and `out_words` are non-null, properly aligned, and writable
    // per the `lfsr_encode` FFI safety contract.
    unsafe {
        *out_ptr = std::ptr::null_mut();
        *out_words = 0;
    }
    if lfsr_ptr.is_null() || !lfsr_ptr.is_aligned() || length.div_ceil(64) > MAX_FFI_WORDS {
        return STATUS_REFUSED;
    }
    if length == 0 {
        return STATUS_DONE;
    }
    let Some(mut stream) = Bitstream::try_zeros(length) else {
        return STATUS_UNAVAILABLE;
    };
    // SAFETY: `lfsr_ptr` is non-null, aligned to `Lfsr16`, and live per caller contract.
    let lfsr = unsafe { &mut *lfsr_ptr };
    lfsr.encode_into(threshold, &mut stream);
    let (ptr, words) = boxed_slice_into_raw_parts(stream.data);
    // SAFETY: `out_ptr` and `out_words` remain valid aligned writable output slots.
    unsafe {
        *out_ptr = ptr;
        *out_words = words;
    }
    STATUS_DONE
}

/// Free a bitstream data array returned by `lfsr_encode` or `sc_cordiv_packed`.
///
/// # Safety
/// `ptr` and `word_count` must match a previous allocation from this library,
/// or `ptr` may be null, which releases nothing. A pointer with `word_count == 0` is refused.
#[no_mangle]
pub unsafe extern "C" fn bitstream_free(ptr: *mut u64, word_count: usize) -> u32 {
    if !ptr.is_null() {
        if !ptr.is_aligned() || word_count == 0 || word_count > MAX_FFI_WORDS {
            return STATUS_REFUSED;
        }
        // SAFETY: `ptr` is non-null, aligned to `u64`, and was allocated with `word_count`
        // elements by `boxed_slice_into_raw_parts` in this library per caller contract.
        let _ = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, word_count)) };
    }
    STATUS_DONE
}

/// Destroy an LFSR instance.
///
/// # Safety
/// `ptr` must have been returned by `lfsr_create`.
#[no_mangle]
pub unsafe extern "C" fn lfsr_destroy(ptr: *mut Lfsr16) -> u32 {
    if !ptr.is_null() {
        if !ptr.is_aligned() {
            return STATUS_REFUSED;
        }
        // SAFETY: `ptr` is non-null, aligned to `Lfsr16`, and was allocated by
        // `lfsr_create` in this library and not yet destroyed per caller contract.
        let _ = unsafe { Box::from_raw(ptr) };
    }
    STATUS_DONE
}

// ---------------------------------------------------------------------------
// CORDIV (C-FFI)
// ---------------------------------------------------------------------------

/// Perform CORDIV stochastic division on packed bitstreams.
/// Allocates result; caller frees with `bitstream_free`.
/// Writes `(null, 0)` for an empty length, a refused input, refused memory, or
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
) -> u32 {
    if out_ptr.is_null() || out_words.is_null() || !out_ptr.is_aligned() || !out_words.is_aligned()
    {
        return STATUS_REFUSED;
    }
    // SAFETY: `out_ptr` and `out_words` are non-null, aligned, and writable per contract.
    unsafe {
        *out_ptr = std::ptr::null_mut();
        *out_words = 0;
    }
    if bit_length == 0 {
        return STATUS_DONE;
    }
    if word_count == 0
        || word_count > MAX_FFI_WORDS
        || x_ptr.is_null()
        || y_ptr.is_null()
        || !x_ptr.is_aligned()
        || !y_ptr.is_aligned()
        || bit_length > word_count.saturating_mul(64)
    {
        return STATUS_REFUSED;
    }
    // SAFETY: `x_ptr` is non-null, aligned to `u64`, and valid for `word_count` elements.
    let x_data = copied(unsafe { slice::from_raw_parts(x_ptr, word_count) });
    // SAFETY: `y_ptr` is non-null, aligned to `u64`, and valid for `word_count` elements.
    let y_data = copied(unsafe { slice::from_raw_parts(y_ptr, word_count) });
    let (Some(x), Some(y), Some(mut result)) = (
        x_data.and_then(|data| Bitstream::try_from_words(data, bit_length)),
        y_data.and_then(|data| Bitstream::try_from_words(data, bit_length)),
        Bitstream::try_zeros(bit_length),
    ) else {
        return STATUS_UNAVAILABLE;
    };
    bitstream::cordiv_into(&x, &y, &mut result);
    let (ptr, words) = boxed_slice_into_raw_parts(result.data);
    // SAFETY: `out_ptr` and `out_words` remain valid aligned writable output slots.
    unsafe {
        *out_ptr = ptr;
        *out_words = words;
    }
    STATUS_DONE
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
        // SAFETY: All three stack arrays are aligned and valid for 1 `u64` element.
        unsafe { sc_and_packed(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 1) };
        assert_eq!(out[0], 0);
    }

    #[test]
    fn packed_popcount() {
        let data = [u64::MAX, u64::MAX];
        // SAFETY: `data` is an aligned stack array of 2 `u64` elements.
        let count = unsafe { sc_popcount_packed(data.as_ptr(), 2) };
        assert_eq!(count, 128);
    }

    #[test]
    fn lfsr_lifecycle() {
        let ptr = lfsr_create(0xACE1);
        assert!(!ptr.is_null());
        // SAFETY: `ptr` was allocated by `lfsr_create` and is live.
        let val = unsafe { lfsr_step(ptr) };
        assert_ne!(val, 0);
        // SAFETY: `ptr` was allocated by `lfsr_create` and is destroyed once.
        unsafe { lfsr_destroy(ptr) };
    }

    #[test]
    fn ffi_lfsr_create_zero_returns_null_without_panicking() {
        assert!(lfsr_create(0).is_null());
        // SAFETY: Passing null is explicitly permitted as a safe no-op.
        assert_eq!(unsafe { lfsr_step(std::ptr::null_mut()) }, 0);
        // SAFETY: Passing null is explicitly permitted as a safe no-op.
        unsafe { lfsr_destroy(std::ptr::null_mut()) };
    }

    #[test]
    fn ffi_null_zero_and_aliasing_guards() {
        // SAFETY: Null pointers are documented no-ops; stack buffers are valid and aligned.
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

            // In-place aliasing in sc_and_packed and sc_mux_packed. The input and the
            // output pointer come from one mutable borrow: taking `as_ptr()` and then
            // `as_mut_ptr()` would invalidate the first pointer before the call reads
            // through it, which Miri reports as undefined behaviour.
            let mut buf = [0xF0F0_F0F0_F0F0_F0F0u64, 0xAAAA_AAAA_AAAA_AAAAu64];
            let mask = [0x0F0F_FFFF_0000_FFFFu64, 0x5555_5555_FFFF_FFFFu64];
            let words = buf.len();
            let in_place = buf.as_mut_ptr();
            sc_and_packed(in_place, mask.as_ptr(), in_place, words);
            assert_eq!(buf, [0x0000_F0F0_0000_F0F0u64, 0x0000_0000_AAAA_AAAAu64]);

            let sel = [0xFFFF_FFFF_0000_0000u64, 0x0000_0000_FFFF_FFFFu64];
            let in_place = buf.as_mut_ptr();
            sc_mux_packed(in_place, mask.as_ptr(), sel.as_ptr(), in_place, words);
            assert_eq!(buf, [0x0000_F0F0_0000_FFFFu64, 0x5555_5555_AAAA_AAAAu64]);
        }
    }

    #[test]
    fn ffi_lfsr_encode_null_and_zero_length_safety() {
        // SAFETY: Valid `lfsr_create` handle and aligned stack output pointers.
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
        // SAFETY: Valid aligned stack arrays and stack output slots; null inputs are safe no-ops.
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

    #[test]
    fn ffi_rejects_unaligned_pointers_and_oversized_word_counts() {
        // Plain `[u8; 64]` arrays have alignment 1, so `+ 1` on them could land on a boundary that the
        // guards accept; `lfsr_destroy` and `bitstream_free` would then free stack bytes. 16-byte aligned
        // buffers make every offset below congruent to 1 modulo 16, which no u64, Lfsr16, pointer or usize
        // address can be.
        #[repr(align(16))]
        struct AlignedBytes([u8; 64]);
        let raw = AlignedBytes([0xAAu8; 64]);
        let mut raw_out = AlignedBytes([0x55u8; 64]);
        let base_in = raw.0.as_ptr();
        let base_out = raw_out.0.as_mut_ptr();
        // SAFETY: Adding 1 byte stays strictly within the 64-byte stack arrays.
        let unaligned_u64_in = unsafe { base_in.add(1) } as *const u64;
        // SAFETY: Adding 1 byte stays strictly within the 64-byte stack array.
        let unaligned_u64_out = unsafe { base_out.add(1) } as *mut u64;
        // SAFETY: Adding 1 byte stays strictly within the 64-byte stack array.
        let unaligned_lfsr = unsafe { base_out.add(1) } as *mut Lfsr16;
        // SAFETY: Adding 1 byte stays strictly within the 64-byte stack array.
        let unaligned_out_ptr = unsafe { base_out.add(1) } as *mut *mut u64;
        // SAFETY: Adding 1 byte stays strictly within the 64-byte stack array.
        let unaligned_out_words = unsafe { base_out.add(17) } as *mut usize;
        assert!(!unaligned_u64_in.is_aligned());
        assert!(!unaligned_u64_out.is_aligned());
        assert!(!unaligned_lfsr.is_aligned());
        assert!(!unaligned_out_ptr.is_aligned());
        assert!(!unaligned_out_words.is_aligned());

        let aligned_a = [0xFFFF_FFFF_FFFF_FFFFu64];
        let aligned_b = [0x0F0F_0F0F_0F0F_0F0Fu64];
        let mut aligned_out = [0xDEAD_BEEF_DEAD_BEEFu64];
        let oversized = MAX_FFI_WORDS + 1;

        // SAFETY: All calls exercise the FFI alignment and MAX_FFI_WORDS rejection paths
        // before any dereference occurs; aligned arrays are valid for 1 word.
        unsafe {
            sc_and_packed(
                unaligned_u64_in,
                aligned_b.as_ptr(),
                aligned_out.as_mut_ptr(),
                1,
            );
            sc_and_packed(
                aligned_a.as_ptr(),
                unaligned_u64_in,
                aligned_out.as_mut_ptr(),
                1,
            );
            sc_and_packed(aligned_a.as_ptr(), aligned_b.as_ptr(), unaligned_u64_out, 1);
            sc_and_packed(
                aligned_a.as_ptr(),
                aligned_b.as_ptr(),
                aligned_out.as_mut_ptr(),
                oversized,
            );
            assert_eq!(aligned_out[0], 0xDEAD_BEEF_DEAD_BEEFu64);

            sc_mux_packed(
                unaligned_u64_in,
                aligned_b.as_ptr(),
                aligned_a.as_ptr(),
                aligned_out.as_mut_ptr(),
                1,
            );
            sc_mux_packed(
                aligned_a.as_ptr(),
                aligned_b.as_ptr(),
                aligned_a.as_ptr(),
                unaligned_u64_out,
                1,
            );
            sc_mux_packed(
                aligned_a.as_ptr(),
                aligned_b.as_ptr(),
                aligned_a.as_ptr(),
                aligned_out.as_mut_ptr(),
                oversized,
            );
            assert_eq!(aligned_out[0], 0xDEAD_BEEF_DEAD_BEEFu64);

            assert_eq!(sc_popcount_packed(unaligned_u64_in, 1), 0);
            assert_eq!(sc_popcount_packed(aligned_a.as_ptr(), oversized), 0);

            assert!(sc_scc_packed(unaligned_u64_in, aligned_b.as_ptr(), 1, 8).is_nan());
            assert!(sc_scc_packed(aligned_a.as_ptr(), unaligned_u64_in, 1, 8).is_nan());
            assert!(sc_scc_packed(aligned_a.as_ptr(), aligned_b.as_ptr(), oversized, 8).is_nan());

            assert_eq!(lfsr_step(unaligned_lfsr), 0);
            lfsr_destroy(unaligned_lfsr);
            bitstream_free(unaligned_u64_out, 1);

            let lfsr = lfsr_create(0xACE1);
            assert!(!lfsr.is_null());
            lfsr_encode(lfsr, 32768, 64, unaligned_out_ptr, unaligned_out_words);
            let mut out_ptr: *mut u64 = std::ptr::dangling_mut::<u64>();
            let mut out_words: usize = 9;
            lfsr_encode(unaligned_lfsr, 32768, 64, &mut out_ptr, &mut out_words);
            assert!(out_ptr.is_null());
            assert_eq!(out_words, 0);
            lfsr_destroy(lfsr);

            sc_cordiv_packed(
                aligned_a.as_ptr(),
                aligned_b.as_ptr(),
                1,
                8,
                unaligned_out_ptr,
                unaligned_out_words,
            );
            out_ptr = std::ptr::dangling_mut::<u64>();
            out_words = 9;
            sc_cordiv_packed(
                unaligned_u64_in,
                aligned_b.as_ptr(),
                1,
                8,
                &mut out_ptr,
                &mut out_words,
            );
            assert!(out_ptr.is_null());
            assert_eq!(out_words, 0);
            assert_eq!(raw_out.0, [0x55u8; 64]);
        }
    }

    #[test]
    fn every_function_without_a_value_says_what_it_did() {
        assert_eq!(core_engine_abi_version(), 2);
        let (words, null) = ([u64::MAX], std::ptr::null::<u64>());
        let word = words.as_ptr();
        let mut out = [0u64];
        let (mut stream, mut count) = (std::ptr::null_mut::<u64>(), 0usize);
        // SAFETY: arrays hold one word, output slots are live, and null pointers are refused.
        unsafe {
            let target = out.as_mut_ptr();
            assert_eq!(sc_and_packed(word, word, target, 1), STATUS_DONE);
            assert_eq!(sc_and_packed(null, word, target, 1), STATUS_REFUSED);
            assert_eq!(sc_and_packed(null, null, target, 0), STATUS_DONE);
            assert_eq!(sc_mux_packed(word, word, word, target, 1), STATUS_DONE);
            assert_eq!(sc_mux_packed(word, word, null, target, 1), STATUS_REFUSED);
            assert_eq!(sc_mux_packed(null, null, null, target, 0), STATUS_DONE);

            let none = std::ptr::null_mut::<Lfsr16>();
            let lfsr = lfsr_create(0xACE1);
            assert_eq!(
                lfsr_encode(none, 1, 64, &mut stream, &mut count),
                STATUS_REFUSED
            );
            assert_eq!(
                lfsr_encode(lfsr, 1, 64, std::ptr::null_mut(), &mut count),
                STATUS_REFUSED
            );
            assert_eq!(
                lfsr_encode(lfsr, 1, 0, &mut stream, &mut count),
                STATUS_DONE
            );
            assert!(stream.is_null() && count == 0);
            assert_eq!(
                lfsr_encode(lfsr, 1, 65, &mut stream, &mut count),
                STATUS_DONE
            );
            assert_eq!(count, 2);
            assert_eq!(bitstream_free(stream, 0), STATUS_REFUSED);
            assert_eq!(bitstream_free(stream, count), STATUS_DONE);
            assert_eq!(lfsr_destroy(lfsr), STATUS_DONE);
            assert_eq!(lfsr_destroy(none), STATUS_DONE);

            let divide = |x, bits, stream: &mut _, count: &mut _| {
                sc_cordiv_packed(x, word, 1, bits, stream, count)
            };
            assert_eq!(divide(null, 8, &mut stream, &mut count), STATUS_REFUSED);
            assert_eq!(divide(word, 0, &mut stream, &mut count), STATUS_DONE);
            assert_eq!(divide(word, 8, &mut stream, &mut count), STATUS_DONE);
            assert_eq!(
                (*stream, bitstream_free(stream, count)),
                (0xFF, STATUS_DONE)
            );
        }
    }

    // Miri ends the program when memory is refused, so the library cannot answer there.
    #[test]
    #[cfg_attr(miri, ignore = "Miri cannot report refused memory to the program")]
    fn a_stream_longer_than_the_memory_is_answered_and_leaves_the_register() {
        let (mut stream, mut count) = (std::ptr::dangling_mut::<u64>(), 9usize);
        // SAFETY: the handle is live until it is destroyed, and both output slots are live.
        unsafe {
            let lfsr = lfsr_create(0xACE1);
            let status = lfsr_encode(lfsr, 1, usize::MAX, &mut stream, &mut count);
            assert_eq!(status, STATUS_UNAVAILABLE);
            assert!(stream.is_null() && count == 0);
            assert_eq!((*lfsr).reg, 0xACE1);
            assert_eq!(lfsr_destroy(lfsr), STATUS_DONE);
        }
    }
}
