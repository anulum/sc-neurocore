// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests of the Go Compte working-memory network

package sccomptewmnetwork

import (
	"math"
	"testing"

	"github.com/anulum/sc-neurocore/accel/services"
)

func newTestNetwork(t *testing.T, spec Spec, state *State) *Network {
	t.Helper()
	network, err := NewNetwork(spec, state)
	if err != nil {
		t.Fatal(err)
	}
	return network
}

func zeroInputs() ([]float64, []uint64, []uint64) {
	return make([]float64, NExcitatory), make([]uint64, NExcitatory), make([]uint64, NInhibitory)
}

// TestFixedPopulationsAndCounterFixture checks the sizes of both populations and which neurons get
// an input event for a fixed seed and counter.
func TestFixedPopulationsAndCounterFixture(t *testing.T) {
	network := newTestNetwork(t, DefaultSpec(), nil)
	if len(network.State.VExcMV) != NExcitatory || len(network.State.VInhMV) != NInhibitory {
		t.Fatal("fixed populations are incomplete")
	}
	counts, err := CounterPoissonCounts(64, 1800, DtMS, 42, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	active := make([]int, 0)
	for index, count := range counts {
		if count != 0 {
			active = append(active, index)
		}
	}
	if len(active) != 2 || active[0] != 49 || active[1] != 61 || sumUint64(counts) != 2 {
		t.Fatalf("counter fixture mismatch: active=%v total=%d", active, sumUint64(counts))
	}
}

// TestIsolatedImpulseMatchesPreservedScalarCell compares one neuron of the network after a single
// input event with the model of the single cell.
func TestIsolatedImpulseMatchesPreservedScalarCell(t *testing.T) {
	network := newTestNetwork(t, DefaultSpec(), nil)
	current, exc, inh := zeroInputs()
	exc[17] = 1
	receipt, err := network.StepWithEvents(current, exc, inh)
	if err != nil {
		t.Fatal(err)
	}
	original := services.NewCompteWMNeuron()
	if _, err = original.StepWithEvents(0, false, true, false); err != nil {
		t.Fatal(err)
	}
	if math.Abs(network.State.VExcMV[17]-original.V) > 2e-14 ||
		math.Abs(network.State.ExternalAMPAExc[17]-original.SAmpa) > 2e-14 {
		t.Fatal("network impulse does not match preserved scalar cell")
	}
	if receipt.ExcitatoryInputEvents != 1 {
		t.Fatal("event receipt lost isolated impulse")
	}
}

// TestRecurrentFFTParityAnchor compares the recurrent input that the network computes by a Fourier
// transform with recorded values.
func TestRecurrentFFTParityAnchor(t *testing.T) {
	state := NewState()
	for index := range state.VExcMV {
		state.VExcMV[index] = -60
	}
	indices := []int{0, 37, 1024, 1901}
	values := []float64{0.2, 0.4, 0.1, 0.3}
	for index := range indices {
		state.RecurrentNMDA[indices[index]] = values[index]
	}
	network := newTestNetwork(t, DefaultSpec(), state)
	current, exc, inh := zeroInputs()
	if _, err := network.StepWithEvents(current, exc, inh); err != nil {
		t.Fatal(err)
	}
	if math.Abs(network.State.VExcMV[113]-(-60.0099068230443)) > 3e-13 {
		t.Fatalf("recurrent parity mismatch: %.17g", network.State.VExcMV[113])
	}
	if network.State.RecurrentNMDA[37] != 0.39992000800000005 {
		t.Fatal("NMDA midpoint fixture mismatch")
	}
}

// TestDeterministicReceiptsAndSeedSeparation checks that equal seeds give equal digests of input,
// spikes and state, and that another seed gives others.
func TestDeterministicReceiptsAndSeedSeparation(t *testing.T) {
	first, err := newTestNetwork(t, DefaultSpec(), nil).Run(0.1, nil, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	second, err := newTestNetwork(t, DefaultSpec(), nil).Run(0.1, nil, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	thirdSpec := DefaultSpec()
	thirdSpec.Seed = 43
	third, err := newTestNetwork(t, thirdSpec, nil).Run(0.1, nil, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	if first.InputSHA256 != second.InputSHA256 || first.SpikeSHA256 != second.SpikeSHA256 ||
		first.FinalStateSHA256 != second.FinalStateSHA256 {
		t.Fatal("same seed is not deterministic")
	}
	if first.InputSHA256 == third.InputSHA256 || first.FinalStateSHA256 == third.FinalStateSHA256 {
		t.Fatal("different seed did not separate receipts")
	}
}

// TestFullPopulationStimulusAndRefractory drives every excitatory neuron to one spike and checks
// the reset and the refractory hold of the next step.
func TestFullPopulationStimulusAndRefractory(t *testing.T) {
	network := newTestNetwork(t, DefaultSpec(), nil)
	stimulus := Stimulus{StartMS: 0, DurationMS: DtMS, CurrentPA: 600000, Kind: "global_current"}
	receipt, err := network.Run(DtMS, []Stimulus{stimulus}, DtMS)
	if err != nil {
		t.Fatal(err)
	}
	if receipt.ExcitatorySpikes != NExcitatory || receipt.Windows[0].Statistics == nil {
		t.Fatal("global current did not recruit complete excitatory population")
	}
	for index := range network.State.VExcMV {
		if network.State.VExcMV[index] != -60 || network.State.RefractoryExcMS[index] != 2 {
			t.Fatal("spike reset/refractory mismatch")
		}
	}
	current, exc, inh := zeroInputs()
	if _, err = network.StepWithEvents(current, exc, inh); err != nil {
		t.Fatal(err)
	}
	for _, voltage := range network.State.VExcMV {
		if voltage != -60 {
			t.Fatal("refractory voltage was not clamped")
		}
	}
}

// TestInvalidInputIsAtomic checks that a current that is no number and an input of the wrong length
// are refused and leave the state as it was.
func TestInvalidInputIsAtomic(t *testing.T) {
	network := newTestNetwork(t, DefaultSpec(), nil)
	before, _ := StateSHA256(network.State)
	current, exc, inh := zeroInputs()
	current[4] = math.NaN()
	if _, err := network.StepWithEvents(current, exc, inh); err == nil {
		t.Fatal("non-finite current did not fail")
	}
	after, _ := StateSHA256(network.State)
	if before != after {
		t.Fatal("invalid current mutated state")
	}
	current[4] = 0
	if _, err := network.StepWithEvents(current, exc[:len(exc)-1], inh); err == nil {
		t.Fatal("invalid shape did not fail")
	}
	after, _ = StateSHA256(network.State)
	if before != after {
		t.Fatal("invalid shape mutated state")
	}
}

// TestRunBoundsAreWholePositiveSteps asks for the number of steps of valid and of refused durations.
func TestRunBoundsAreWholePositiveSteps(t *testing.T) {
	refused := []float64{math.NaN(), math.Inf(1), 0, -DtMS, 0.03, 1e-13, 1e300, 1e308}
	for _, bound := range refused {
		network := newTestNetwork(t, DefaultSpec(), nil)
		if _, err := network.Run(bound, nil, DtMS); err == nil {
			t.Fatalf("a run of %g ms was accepted", bound)
		}
		if _, err := network.Run(DtMS, nil, bound); err == nil {
			t.Fatalf("a statistics window of %g ms was accepted", bound)
		}
		if network.State.StepIndex != 0 {
			t.Fatal("a refused run moved the state")
		}
	}
	// 699,098 steps; the division gives the next binary64 value below that number.
	receipt, err := newTestNetwork(t, DefaultSpec(), nil).Run(2*DtMS, nil, 13981.96)
	if err != nil {
		t.Fatal(err)
	}
	if receipt.Steps != 2 || len(receipt.Windows) != 1 || receipt.Windows[0].EndMS != 2*DtMS {
		t.Fatalf("unexpected windows: %+v", receipt)
	}
}

// TestCurrentsBeyondTheDigestAreRefused gives currents that 64-bit counts of 1e-9 pA cannot hold.
func TestCurrentsBeyondTheDigestAreRefused(t *testing.T) {
	network := newTestNetwork(t, DefaultSpec(), nil)
	for _, value := range []float64{9.1e9, -9.1e9, 1.7e308} {
		current := make([]float64, NExcitatory)
		current[5] = value
		if _, err := network.Step(current); err == nil {
			t.Fatalf("a current of %g pA was accepted", value)
		}
	}
	global := func(start, current float64) Stimulus {
		return Stimulus{StartMS: start, DurationMS: 2 * DtMS, CurrentPA: current, Kind: "global_current"}
	}
	for _, stimuli := range [][]Stimulus{{global(0, 9.1e9)}, {global(0, 5e9), global(DtMS, 5e9)}} {
		if _, err := network.Run(4*DtMS, stimuli, DtMS); err == nil {
			t.Fatalf("the stimuli %+v were accepted", stimuli)
		}
	}
	if network.State.StepIndex != 0 {
		t.Fatal("a refused current moved the state")
	}
	if _, err := network.Run(4*DtMS, []Stimulus{global(0, 9e9), global(2*DtMS, 9e9)}, DtMS); err != nil {
		t.Fatal(err)
	}
}

// TestEveryWholeRateOfTheEnvelopeIsSampled runs the network at every whole rate that its drive may have.
func TestEveryWholeRateOfTheEnvelopeIsSampled(t *testing.T) {
	for rate := 1; rate <= 32000; rate++ {
		counts, err := CounterPoissonCounts(1, float64(rate), 1, 42, 0, 0)
		if err != nil {
			t.Fatalf("%d Hz: %v", rate, err)
		}
		if counts[0] > 120 {
			t.Fatalf("%d Hz gave %d events in one step", rate, counts[0])
		}
	}
	if _, err := CounterPoissonCounts(1, 32001, 1, 42, 0, 0); err == nil {
		t.Fatal("a mean above the envelope was accepted")
	}
}
