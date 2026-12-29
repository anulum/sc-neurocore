// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Go publication of a replay result

package main

import (
	"runtime/cgo"
	"testing"
	"unsafe"

	"github.com/anulum/sc-neurocore/accel/conversion"
)

// TestPublishRefusesASlotThatCouldNotBeAllocated checks that memory which C refused publishes nothing.
func TestPublishRefusesASlotThatCouldNotBeAllocated(t *testing.T) {
	if publish(&conversion.ReplayResult{Output: []float64{1, 2}}, nil) {
		t.Fatal("a result was published without a slot")
	}
}

// TestPublishStoresAHandleOfThePinnedOwner checks that the slot leads to the owner of the same result.
func TestPublishStoresAHandleOfThePinnedOwner(t *testing.T) {
	result := &conversion.ReplayResult{Output: []float64{3, 4}}
	var slot uintptr
	if !publish(result, unsafe.Pointer(&slot)) {
		t.Fatal("a result with a slot was refused")
	}
	handle := cgo.Handle(slot)
	retained, ok := handle.Value().(*owner)
	if !ok || retained.result != result {
		t.Fatal("the stored handle does not lead to the published result")
	}
	retained.pins.Unpin()
	handle.Delete()
}
