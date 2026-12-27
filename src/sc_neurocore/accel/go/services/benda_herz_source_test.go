// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests of the Go Benda-Herz neuron

package services

import (
	"math"
	"testing"
)

func TestBendaHerzSourceDefaults(t *testing.T) {
	s := NewBendaHerzNeuron()
	if !s.Valid() || s.OnsetGain != 60.0 || s.AdaptationSlope != 0.1 {
		t.Fatal("invalid source defaults")
	}
}

func TestBendaHerzSourcePhaseReset(t *testing.T) {
	s := NewBendaHerzNeuron()
	s.Phase = 0.99
	s.Dt = 1.0
	s.AdaptationSlope = 0.0
	if got := s.Step(1.0); got != 1 || s.Phase != 0.0 {
		t.Fatalf("got spike=%d phase=%g", got, s.Phase)
	}
}

// TestBendaHerzRefusesWhatLeavesTheRangeOfTheModel checks that a step whose result is no
// finite number, or holds more than one event, returns -1 and keeps the state.
func TestBendaHerzRefusesWhatLeavesTheRangeOfTheModel(t *testing.T) {
	cases := map[string]struct {
		change  func(*BendaHerzNeuronState)
		current float64
	}{
		"first stage":        {func(s *BendaHerzNeuronState) { s.A = 1.7e308; s.AdaptationSlope = 0 }, -1.7e308},
		"second stage":       {func(s *BendaHerzNeuronState) { s.A = 1; s.TauA = 0.1; s.Dt = 0.3 }, 0},
		"third stage":        {func(s *BendaHerzNeuronState) { s.A = 1; s.TauA = 0.1; s.AdaptationSlope = 1; s.OnsetGain = 10 }, 1.5},
		"fourth stage":       {func(s *BendaHerzNeuronState) { s.A = 1; s.TauA = 0.1; s.Dt = 0.19 }, 0},
		"rate":               {func(s *BendaHerzNeuronState) { s.OnsetGain = 1e200 }, 1e300},
		"two events at once": {func(*BendaHerzNeuronState) {}, 1e8},
		"parameter":          {func(s *BendaHerzNeuronState) { s.Dt = -0.1 }, 1},
		"current":            {func(*BendaHerzNeuronState) {}, math.NaN()},
	}
	for name, c := range cases {
		s := NewBendaHerzNeuron()
		c.change(s)
		before := *s
		if event := s.Step(c.current); event != -1 || *s != before {
			t.Errorf("%s: event %d, state %+v", name, event, *s)
		}
	}
}
