// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li

package services

import (
	"math"
	"testing"
)

// TestQuadraticIFCurrentBalance compares the voltage after one step with the closed form for a
// positive current.
func TestQuadraticIFCurrentBalance(t *testing.T) {
	s := NewQuadraticIFNeuron()
	before := s.V
	spike, err := s.Step(0.5)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if spike != 0 {
		t.Fatalf("unexpected spike: %d", spike)
	}
	rootI := math.Sqrt(0.5)
	expected := rootI * math.Tan(math.Atan(before/rootI)+rootI*s.Dt)
	if math.Abs(s.V-expected) > 1e-12 {
		t.Fatalf("unexpected v: %.17g want %.17g", s.V, expected)
	}
}

// TestQuadraticIFInvalidCurrentPreservesState checks that a current that is no number is refused
// and changes nothing.
func TestQuadraticIFInvalidCurrentPreservesState(t *testing.T) {
	s := NewQuadraticIFNeuron()
	s.V = -0.25
	before := s.V
	if _, err := s.Step(math.NaN()); err == nil {
		t.Fatal("invalid current was accepted")
	}
	if s.V != before {
		t.Fatalf("state mutated: before=%v after=%v", before, s.V)
	}
}

// TestQuadraticIFNonFiniteIncrementPreservesState checks that a step beyond the number range is
// refused and changes nothing.
func TestQuadraticIFNonFiniteIncrementPreservesState(t *testing.T) {
	s := NewQuadraticIFNeuron()
	s.V = -0.25
	before := s.V
	if _, err := s.Step(-1.0e308); err == nil {
		t.Fatal("non-finite exact-flow candidate was accepted")
	}
	if s.V != before {
		t.Fatalf("state mutated: before=%v after=%v", before, s.V)
	}
}

// TestQuadraticIFFixedPointPreserved checks that the voltage stays on its fixed point.
func TestQuadraticIFFixedPointPreserved(t *testing.T) {
	s := NewQuadraticIFNeuron()
	spike, err := s.Step(-1.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if spike != 0 || s.V != -1.0 {
		t.Fatalf("fixed point changed: spike=%d v=%.17g", spike, s.V)
	}
}

// TestQuadraticIFExactFlowResetsOnPeakCrossing checks that a step across the peak gives a spike and
// the reset voltage.
func TestQuadraticIFExactFlowResetsOnPeakCrossing(t *testing.T) {
	s := NewQuadraticIFNeuron()
	s.V = 0.95
	s.Dt = 0.5
	spike, err := s.Step(1.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if spike != 1 || s.V != s.VReset {
		t.Fatalf("expected reset spike, got spike=%d v=%.17g", spike, s.V)
	}
}

// TestQuadraticIFTraceCarriesFullContract checks the trace and the last voltage of a run with other
// parameters.
func TestQuadraticIFTraceCarriesFullContract(t *testing.T) {
	initial := QuadraticIFNeuronState{
		V:      -0.37,
		VReset: -1.3,
		VPeak:  1.7,
		Dt:     0.037,
	}
	trace, spikes, finalV, err := SimulateQuadraticIFTrace(initial, 400, 2.2)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(trace) != 400 || spikes <= 0 || finalV != trace[len(trace)-1] {
		t.Fatalf("bad trace contract: len=%d spikes=%d final=%.17g", len(trace), spikes, finalV)
	}
}

// TestQuadraticIFTraceRejectsBeforeEmission checks that a refused run returns the initial voltage
// and no trace.
func TestQuadraticIFTraceRejectsBeforeEmission(t *testing.T) {
	initial := *NewQuadraticIFNeuron()
	trace, spikes, finalV, err := SimulateQuadraticIFTrace(initial, 1, math.NaN())
	if err == nil || trace != nil || spikes != 0 || finalV != initial.V {
		t.Fatalf(
			"rejection contract failed: err=%v trace=%v spikes=%d final=%.17g",
			err,
			trace,
			spikes,
			finalV,
		)
	}
}

// TestLathamQuadraticIFCompletePacket checks the traces and the ten spikes of the neuron of Latham
// et al. (2000).
func TestLathamQuadraticIFCompletePacket(t *testing.T) {
	initial := *NewLatham2000QuadraticIF()
	trace, events, finalV, err := SimulateQuadraticIFComplete(initial, 240, 4.0)
	if err != nil {
		t.Fatalf("unexpected source-profile error: %v", err)
	}
	count := 0
	for _, event := range events {
		count += int(event)
	}
	if len(trace) != 240 || len(events) != 240 || count != 10 {
		t.Fatalf("bad source packet: trace=%d events=%d count=%d", len(trace), len(events), count)
	}
	if finalV != trace[len(trace)-1] || initial.V != -1.0 {
		t.Fatalf("batch mutation/final-state contract failed: initial=%v final=%v", initial.V, finalV)
	}
}

// BenchmarkQuadraticIFExactFlow measures one exact step at a constant current.
func BenchmarkQuadraticIFExactFlow(b *testing.B) {
	s := NewQuadraticIFNeuron()
	spikes := 0
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		spike, err := s.Step(0.5)
		if err != nil {
			b.Fatalf("unexpected error: %v", err)
		}
		spikes += spike
	}
	if spikes < 0 {
		b.Fatal("unreachable")
	}
}
