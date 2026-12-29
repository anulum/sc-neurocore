// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests of the checks for sizes and addresses of a C caller

package buffers

import (
	"math"
	"testing"
	"unsafe"
)

// TestCountMultipliesExtentsWithinTheAddressRange covers empty, whole and impossible shapes.
func TestCountMultipliesExtentsWithinTheAddressRange(t *testing.T) {
	const most = math.MaxInt / 8
	for _, row := range []struct {
		extents []int
		count   int
	}{
		{nil, 1}, {[]int{3}, 3}, {[]int{3, 4, 5}, 60}, {[]int{0}, 0}, {[]int{7, 0}, 0}, {[]int{0, 7}, 0},
		{[]int{most}, most}, {[]int{1, most}, most}, {[]int{most, 2}, -1}, {[]int{most + 1}, -1},
		{[]int{math.MaxInt, math.MaxInt}, -1}, {[]int{-1}, -1}, {[]int{0, -1}, -1}, {[]int{-1, -1}, -1},
	} {
		if count := Count(row.extents...); count != row.count {
			t.Errorf("Count(%v) = %d, want %d", row.extents, count, row.count)
		}
	}
}

// TestUnusableAsksForAnAddressOnlyWhereElementsAre covers each reason and the empty buffer.
func TestUnusableAsksForAnAddressOnlyWhereElementsAre(t *testing.T) {
	value := 0.0
	here := unsafe.Pointer(&value)
	for _, row := range []struct {
		count     int
		addresses []unsafe.Pointer
		unusable  bool
	}{
		{1, []unsafe.Pointer{here, here}, false}, {0, []unsafe.Pointer{nil}, false}, {limit, []unsafe.Pointer{here}, false},
		{1, []unsafe.Pointer{nil}, true}, {1, []unsafe.Pointer{here, nil}, true}, {-1, []unsafe.Pointer{here}, true},
		{limit + 1, []unsafe.Pointer{here}, true},
	} {
		if unusable := Unusable(row.count, row.addresses...); unusable != row.unusable {
			t.Errorf("Unusable(%d, %v) = %t", row.count, row.addresses, unusable)
		}
	}
}
