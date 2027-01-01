// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Evolution kernels called through their public C interfaces

//! Check the return value or caller's buffer after each refused call and a valid call.

use crate::{
    crossover_uniform_ffi, genomic_distance, genomic_distance_ffi, point_mutation_ffi, STATUS_DONE,
    STATUS_REFUSED,
};
use std::mem::size_of;
use std::ptr::{null, null_mut};

const TOO_MANY: usize = isize::MAX as usize / size_of::<f64>() + 1;

/// The second byte in this buffer cannot be aligned for a double.
#[repr(align(16))]
struct Storage([u8; 32]);

impl Storage {
    fn misaligned(&mut self) -> *mut f64 {
        let address = self.0.as_mut_ptr().wrapping_add(1).cast::<f64>();
        assert!(!address.is_aligned());
        address
    }
}

#[test]
fn empty_genomes_have_zero_distance_without_reading_either_buffer() {
    assert_eq!(genomic_distance(&[], &[]), 0.0);
    // SAFETY: A zero length explicitly permits null buffers.
    assert_eq!(unsafe { genomic_distance_ffi(null(), null(), 0) }, 0.0);
}

#[test]
fn distance_distinguishes_bad_arguments_from_identical_genomes() {
    let left = [1.0, 2.0];
    let right = [3.0, 4.0];
    let (a, b) = (left.as_ptr(), right.as_ptr());
    let mut bytes = Storage([0x55; 32]);
    let bad = bytes.misaligned().cast_const();
    for (x, y, len) in [
        (null(), b, 2),
        (a, null(), 2),
        (bad, b, 2),
        (a, bad, 2),
        (a, b, TOO_MANY),
    ] {
        // SAFETY: These invalid arguments are refused before either buffer is read.
        assert!(unsafe { genomic_distance_ffi(x, y, len) }.is_nan());
    }
    // SAFETY: Both reads refer to the same two live, immutable doubles.
    assert_eq!(unsafe { genomic_distance_ffi(a, a, 2) }, 0.0);
}

#[test]
fn refused_crossover_preserves_the_destination() {
    let left = [1.0, 2.0];
    let right = [3.0, 4.0];
    let mask = [1, 0];
    let (a, b, m) = (left.as_ptr(), right.as_ptr(), mask.as_ptr());
    let mut input = Storage([0; 32]);
    let bad = input.misaligned().cast_const();
    let mut output = Storage([0x55; 32]);
    let mut dest = [9.0, 8.0];
    for (x, y, bits, len) in [
        (null(), b, m, 2),
        (a, null(), m, 2),
        (a, b, null(), 2),
        (bad, b, m, 2),
        (a, bad, m, 2),
        (a, b, m, 0),
        (a, b, m, TOO_MANY),
    ] {
        // SAFETY: Rejection precedes any reads, and dest is a separate pair of doubles.
        let status = unsafe { crossover_uniform_ffi(x, y, bits, dest.as_mut_ptr(), len) };
        assert_eq!(
            status,
            if len == 0 {
                STATUS_DONE
            } else {
                STATUS_REFUSED
            }
        );
        assert_eq!(dest, [9.0, 8.0]);
    }
    // SAFETY: The first two destinations cause an early return. All live buffers
    // in the final call have two elements and do not overlap.
    let answers = unsafe {
        [
            crossover_uniform_ffi(a, b, m, null_mut(), 2),
            crossover_uniform_ffi(a, b, m, output.misaligned(), 2),
            crossover_uniform_ffi(a, b, m, dest.as_mut_ptr(), 2),
        ]
    };
    assert_eq!(answers, [STATUS_REFUSED, STATUS_REFUSED, STATUS_DONE]);
    assert_eq!(output.0, [0x55; 32]);
    assert_eq!(dest, [1.0, 4.0]);
}

#[test]
fn refused_mutation_preserves_the_genome() {
    let mask = [1, 0];
    let noise = [0.5, 0.5];
    let (m, n) = (mask.as_ptr(), noise.as_ptr());
    let mut input = Storage([0; 32]);
    let mut output = Storage([0x55; 32]);
    let mut gene = [5.0, 6.0];
    for (bits, values, len) in [
        (null(), n, 2),
        (m, null(), 2),
        (m, input.misaligned().cast_const(), 2),
        (m, n, 0),
        (m, n, TOO_MANY),
    ] {
        // SAFETY: Rejection precedes any reads, and gene is a separate pair of doubles.
        let status = unsafe { point_mutation_ffi(gene.as_mut_ptr(), bits, values, len) };
        assert_eq!(
            status,
            if len == 0 {
                STATUS_DONE
            } else {
                STATUS_REFUSED
            }
        );
        assert_eq!(gene, [5.0, 6.0]);
    }
    // SAFETY: Null and unaligned destinations return early. The final call
    // receives distinct live buffers with two elements each.
    let answers = unsafe {
        [
            point_mutation_ffi(null_mut(), m, n, 2),
            point_mutation_ffi(output.misaligned(), m, n, 2),
            point_mutation_ffi(gene.as_mut_ptr(), m, n, 2),
        ]
    };
    assert_eq!(answers, [STATUS_REFUSED, STATUS_REFUSED, STATUS_DONE]);
    assert_eq!(output.0, [0x55; 32]);
    assert_eq!(gene, [5.0 + 0.5 * (5.0 + 1e-8), 6.0]);
}
