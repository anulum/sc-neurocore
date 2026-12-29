// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Sizes and addresses that a C caller hands to an exported function

// Package buffers checks the sizes and addresses of a C caller before a slice is made of them.
//
// A slice over a NULL address, of a negative length or beyond the address range ends the
// whole process of the caller, so an exported function asks here first and returns its refusal.
package buffers

import (
	"math"
	"unsafe"
)

// limit is the largest number of eight-byte elements that the address range holds.
const limit = math.MaxInt / 8

// Count returns how many elements a buffer with these extents holds, or -1 when an extent is
// negative or the buffer exceeds the address range.
func Count(extents ...int) int {
	count := 1
	for _, extent := range extents {
		if extent < 0 || (extent > 0 && count > limit/extent) {
			return -1
		}
		count *= extent
	}
	return count
}

// Unusable reports whether no slice of count elements can be made at one of the addresses:
// the count is negative or beyond the address range, or there are elements and an address is
// NULL. A buffer without elements needs no address.
func Unusable(count int, addresses ...unsafe.Pointer) bool {
	if count <= 0 || count > limit {
		return count != 0
	}
	for _, address := range addresses {
		if address == nil {
			return true
		}
	}
	return false
}
