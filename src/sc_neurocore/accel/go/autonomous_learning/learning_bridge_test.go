// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Go Cgo bridge test for autonomous_learning Rust C-FFI

package autonomous_learning

import (
	"errors"
	"math"
	"os"
	"os/exec"
	"strings"
	"testing"
	"unsafe"
)

// withoutThreads names the variable that tells a run of this test program to be the inner one of
// TestLayerThatFailsInside.
const withoutThreads = "AUTONOMOUS_LEARNING_TEST_WITHOUT_THREADS"

func requirePanic(t *testing.T, operation func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatal("expected operation to panic")
		}
	}()
	operation()
}

// TestNewPlasticityRule checks that a presynaptic spike followed by a postsynaptic one raises the
// weight of a spike-timing rule. It skips without the library.
func TestNewPlasticityRule(t *testing.T) {
	rule := NewPlasticityRule(RuleStdp, 0.5, 0.1, 0.05)
	if rule == nil {
		t.Skip("C-FFI Library not found, skipping integration test.")
		return
	}
	defer rule.Destroy()

	initialWeight := rule.Weight()
	if initialWeight != 0.5 {
		t.Errorf("Expected initial weight to be 0.5, got %f", initialWeight)
	}

	// STDP pre-before-post should potentiate
	if err := rule.Step(true, false, 0.0); err != nil {
		t.Fatal(err)
	}
	if err := rule.StepDt(false, true, 0.0, DefaultDt); err != nil {
		t.Fatal(err)
	}

	newWeight := rule.Weight()
	if newWeight <= initialWeight {
		t.Errorf("Expected weight to increase after LTP timing, but got %f from %f", newWeight, initialWeight)
	}

	if err := rule.Reset(); err != nil {
		t.Fatal(err)
	}
}

// TestEligentLearner steps a learner and checks the refusal of a zero timestep and of a closed
// handle. It skips without the library.
func TestEligentLearner(t *testing.T) {
	learner := NewEligentLearner(1.0, 0.1, 0.5)
	if learner == nil {
		t.Skip("C-FFI Library not found, skipping integration test.")
		return
	}
	defer learner.Destroy()

	// Should not crash when stepping
	if err := learner.Step(true, true, 1.0); err != nil {
		t.Fatal(err)
	}
	if err := learner.StepDt(true, true, 0, 0); !errors.Is(err, ErrInvalidTimestep) {
		t.Fatalf("expected invalid timestep error, got %v", err)
	}
	learner.Destroy()
	if err := learner.Step(true, true, 0); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected closed handle error, got %v", err)
	}
}

// TestRuleLayer steps a layer of ten rules and reads ten weights back. It skips without the
// library.
func TestRuleLayer(t *testing.T) {
	layer := NewRuleLayer(10, RuleStdp, 0.5, 0.1, 0.05)
	if layer == nil {
		t.Skip("C-FFI Library not found, skipping integration test.")
		return
	}
	defer layer.Destroy()

	pre := make([]bool, 10)
	post := make([]bool, 10)
	rewards := make([]float32, 10)

	// Simulate one step for the entire layer
	if err := layer.Step(pre, post, rewards); err != nil {
		t.Fatal(err)
	}
	if err := layer.StepDt(pre, post, rewards, DefaultDt); err != nil {
		t.Fatal(err)
	}

	weights, err := layer.TryGetWeights()
	if err != nil {
		t.Fatal(err)
	}
	if len(weights) != 10 {
		t.Errorf("Expected 10 weights, got %d", len(weights))
	}
}

// TestConstructorsRejectUnsafeDomains checks that no constructor makes a rule, a learner or a layer
// from an unknown type or a value outside its range.
func TestConstructorsRejectUnsafeDomains(t *testing.T) {
	nan := float32(math.NaN())
	if NewPlasticityRule(99, 0.5, 0.1, 0.05) != nil {
		t.Fatal("invalid rule type must fail")
	}
	if NewPlasticityRule(RuleStdp, nan, 0.1, 0.05) != nil {
		t.Fatal("non-finite rule weight must fail")
	}
	if NewPlasticityRule(RuleStdp, 0.5, -0.1, 0.05) != nil {
		t.Fatal("negative rule parameter must fail")
	}
	if NewEligentLearner(0, 0.1, 0.5) != nil {
		t.Fatal("non-positive threshold must fail")
	}
	if NewEligentLearner(1, -0.1, 0.5) != nil {
		t.Fatal("negative target rate must fail")
	}
	if NewRuleLayer(0, RuleStdp, 0.5, 0.1, 0.05) != nil {
		t.Fatal("zero-length layer must fail before taking slice addresses")
	}
	if NewRuleLayer(1, RuleStdp, 1.1, 0.1, 0.05) != nil {
		t.Fatal("out-of-domain layer weight must fail")
	}
}

// TestRuleRejectsClosedAndInvalidStep checks the errors of a rule for a wrong timestep, a reward
// that is no number, a closed handle and an absent rule. It skips without the library.
func TestRuleRejectsClosedAndInvalidStep(t *testing.T) {
	rule := NewPlasticityRule(RuleStdp, 0.5, 0.1, 0.05)
	if rule == nil {
		t.Skip("C-FFI Library not found, skipping integration test.")
	}
	if err := rule.StepDt(true, false, 0, 0); !errors.Is(err, ErrInvalidTimestep) {
		t.Fatalf("expected invalid timestep error, got %v", err)
	}
	if err := rule.StepDt(true, false, float32(math.NaN()), DefaultDt); !errors.Is(err, ErrInvalidReward) {
		t.Fatalf("expected invalid reward error, got %v", err)
	}
	rule.Destroy()
	if _, err := rule.TryWeight(); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected closed handle error, got %v", err)
	}
	if err := rule.Reset(); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected closed handle error, got %v", err)
	}
	requirePanic(t, func() { rule.Weight() })
	var absent *PlasticityRule
	if err := absent.Step(true, false, 0); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected closed handle error, got %v", err)
	}
	absent.Destroy()
}

// TestLayerRejectsShortAndInvalidBuffers checks the errors of a layer for short slices, a zero
// timestep, an infinite reward and a closed handle. It skips without the library.
func TestLayerRejectsShortAndInvalidBuffers(t *testing.T) {
	layer := NewRuleLayer(2, RuleStdp, 0.5, 0.1, 0.05)
	if layer == nil {
		t.Skip("C-FFI Library not found, skipping integration test.")
	}
	defer layer.Destroy()
	if err := layer.Step([]bool{true}, []bool{false}, []float32{0}); !errors.Is(err, ErrLengthMismatch) {
		t.Fatalf("expected length mismatch error, got %v", err)
	}
	if err := layer.StepDt(
		[]bool{true, false}, []bool{false, true}, []float32{0, 0}, 0,
	); !errors.Is(err, ErrInvalidTimestep) {
		t.Fatalf("expected invalid timestep error, got %v", err)
	}
	if err := layer.Step(
		[]bool{true, false}, []bool{false, true}, []float32{0, float32(math.Inf(1))},
	); !errors.Is(err, ErrInvalidReward) {
		t.Fatalf("expected invalid reward error, got %v", err)
	}
	layer.Destroy()
	if _, err := layer.TryGetWeights(); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected closed handle error, got %v", err)
	}
	requirePanic(t, func() { layer.GetWeights() })
}

// TestLayerRefusesAByteThatIsNoBool hands over memory that says bool and holds a 2. It skips without
// the library.
func TestLayerRefusesAByteThatIsNoBool(t *testing.T) {
	layer := NewRuleLayer(1, RuleStdp, 0.5, 0.1, 0.05)
	if layer == nil {
		t.Skip("C-FFI Library not found, skipping integration test.")
	}
	defer layer.Destroy()
	memory := []byte{2}
	unclear := unsafe.Slice((*bool)(unsafe.Pointer(&memory[0])), 1)
	if err := layer.Step(unclear, []bool{true}, []float32{0}); !errors.Is(err, ErrRefused) {
		t.Fatalf("expected refused arguments, got %v", err)
	}
	if weights, err := layer.TryGetWeights(); err != nil || weights[0] != 0.5 {
		t.Fatalf("expected the weight as it was, got %v and %v", weights, err)
	}
}

// TestLayerThatFailsInside runs this program once more where the library can start no thread. The
// layer reports the failure in every call from then on, and the program lives.
func TestLayerThatFailsInside(t *testing.T) {
	if os.Getenv(withoutThreads) == "" {
		inner := exec.Command(os.Args[0], "-test.run=^TestLayerThatFailsInside$", "-test.v")
		inner.Env = append(os.Environ(), withoutThreads+"=1", "RUST_MIN_STACK=140737488355328")
		output, err := inner.CombinedOutput()
		if err != nil || !strings.Contains(string(output), "--- PASS: TestLayerThatFailsInside") {
			t.Fatalf("the inner program ended with %v:\n%s", err, output)
		}
		return
	}
	layer := NewRuleLayer(1, RuleStdp, 0.5, 0.1, 0.05)
	if layer == nil {
		t.Fatal("no layer")
	}
	defer layer.Destroy()
	for range 2 {
		if err := layer.Step([]bool{true}, []bool{true}, []float32{0}); !errors.Is(err, ErrFailed) {
			t.Fatalf("expected a failure inside the library, got %v", err)
		}
	}
	if _, err := layer.TryGetWeights(); !errors.Is(err, ErrFailed) {
		t.Fatalf("expected a failed layer, got %v", err)
	}
}
