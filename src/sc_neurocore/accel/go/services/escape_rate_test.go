// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Go tests for escape_rate

package services

import (
	"math"
	"testing"
)

// TestEscapeRateStepMatchesMembraneBalanceBelowSaturation compares the voltage after one step with
// its closed form.
func TestEscapeRateStepMatchesMembraneBalanceBelowSaturation(t *testing.T) {
	state := NewEscapeRateNeuron()
	v0 := state.V
	current := 10.0
	vInf := state.VRest + state.Resistance*current
	expected := vInf + (v0-vInf)*math.Exp(-state.Dt/state.TauM)

	spike, err := state.Step(current)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if spike != 0 {
		t.Fatalf("unexpected deterministic saturation spike: %d", spike)
	}
	if math.Abs(state.V-expected) > 1e-14 {
		t.Fatalf("voltage mismatch: got %.17g want %.17g", state.V, expected)
	}
}

// TestEscapeRateExactFlowDiffersFromEulerWhenDtIsLarge checks that a large step gives the closed
// form and not the value of an Euler step.
func TestEscapeRateExactFlowDiffersFromEulerWhenDtIsLarge(t *testing.T) {
	state := NewEscapeRateNeuron()
	state.V = -65.0
	state.Dt = 5.0
	state.Rho0 = 1.0e-12
	current := 10.0
	v0 := state.V
	vInf := state.VRest + state.Resistance*current
	euler := v0 + (-(v0-state.VRest)+state.Resistance*current)/state.TauM*state.Dt
	expected := vInf + (v0-vInf)*math.Exp(-state.Dt/state.TauM)

	spike, err := state.Step(current)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if spike != 0 {
		t.Fatalf("unexpected deterministic saturation spike: %d", spike)
	}
	if math.Abs(state.V-expected) > 1e-14 {
		t.Fatalf("voltage mismatch: got %.17g want %.17g", state.V, expected)
	}
	if math.Abs(state.V-euler) < 1e-3 {
		t.Fatalf("exact-flow candidate collapsed to Euler: got %.17g euler %.17g", state.V, euler)
	}
}

// TestEscapeRateRejectsInvalidRuntimeStateBeforeMutation checks that a zero threshold width is
// refused and changes nothing.
func TestEscapeRateRejectsInvalidRuntimeStateBeforeMutation(t *testing.T) {
	state := NewEscapeRateNeuron()
	state.V = -65.0
	state.DeltaU = 0.0

	if _, err := state.Step(1.0); err == nil {
		t.Fatalf("expected invalid delta_u to fail")
	}
	if state.V != -65.0 {
		t.Fatalf("invalid runtime state mutated voltage to %.17g", state.V)
	}
}

// TestEscapeRateRejectsNonFiniteUpdateBeforeMutation checks that a voltage beyond the number range
// is refused and changes nothing.
func TestEscapeRateRejectsNonFiniteUpdateBeforeMutation(t *testing.T) {
	state := NewEscapeRateNeuron()
	state.V = -65.0
	state.VThreshold = 1.0e308
	state.Resistance = 1.0e308

	if _, err := state.Step(1.0e308); err == nil {
		t.Fatalf("expected overflowing membrane candidate to fail")
	}
	if state.V != -65.0 {
		t.Fatalf("overflowing update mutated voltage to %.17g", state.V)
	}
}

// TestEscapeRateRejectsNonFiniteHazardBeforeMutation checks that a hazard beyond the number range
// is refused and changes nothing.
func TestEscapeRateRejectsNonFiniteHazardBeforeMutation(t *testing.T) {
	state := NewEscapeRateNeuron()
	state.V = -50.0
	state.Rho0 = 1.0e308
	state.Dt = 1.0e308

	if _, err := state.Step(0.0); err == nil {
		t.Fatalf("expected overflowing escape hazard to fail")
	}
	if state.V != -50.0 {
		t.Fatalf("overflowing hazard mutated voltage to %.17g", state.V)
	}
}

// TestEscapeRateSeededSequenceAndResetReplay checks that Reset restores the seed, so that the same
// 1,000 spikes follow again.
func TestEscapeRateSeededSequenceAndResetReplay(t *testing.T) {
	state := NewEscapeRateNeuronWithSeed(42)
	first := make([]uint8, 1000)
	for index := range first {
		spike, err := state.Step(30.0)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		first[index] = uint8(spike)
	}
	finalRNG := state.RNGState
	state.Reset()
	for index, expected := range first {
		spike, err := state.Step(30.0)
		if err != nil {
			t.Fatalf("unexpected replay error: %v", err)
		}
		if uint8(spike) != expected {
			t.Fatalf("event mismatch at %d: got %d want %d", index, spike, expected)
		}
	}
	if state.RNGState != finalRNG {
		t.Fatalf("RNG replay mismatch: got %d want %d", state.RNGState, finalRNG)
	}
}

// TestSimulateEscapeRateTracePreservesCallerState checks the lengths of a run and that the state of
// the caller stays as it was.
func TestSimulateEscapeRateTracePreservesCallerState(t *testing.T) {
	initial := *NewEscapeRateNeuronWithSeed(0xACE1)
	trace, events, final, err := SimulateEscapeRateTrace(initial, 128, 30.0)
	if err != nil {
		t.Fatalf("unexpected batch error: %v", err)
	}
	if len(trace) != 128 || len(events) != 128 || final.RNGState == initial.RNGState {
		t.Fatalf("malformed batch result")
	}
	if initial.V != -70.0 || initial.RNGState != 0xACE1 {
		t.Fatalf("batch mutated caller state")
	}
}

// BenchmarkEscapeRateExactFlow measures one exact step with a constant current.
func BenchmarkEscapeRateExactFlow(b *testing.B) {
	state := NewEscapeRateNeuron()
	for i := 0; i < b.N; i++ {
		_, err := state.Step(30.0)
		if err != nil {
			b.Fatalf("unexpected error: %v", err)
		}
	}
	if !finite(state.V) {
		b.Fatalf("non-finite final voltage: %v", state.V)
	}
}
