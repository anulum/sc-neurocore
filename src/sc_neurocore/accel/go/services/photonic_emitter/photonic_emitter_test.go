// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Photonic crosstalk service tests and benchmark

package photonic_emitter

import (
	"math"
	"testing"
)

func closeEnough(actual, expected float64) bool {
	return math.Abs(actual-expected) < 1.0e-15
}

// TestAnalyzePairGoldenParity compares coupling and isolation of one pair of waveguides with the
// values of the other languages.
func TestAnalyzePairGoldenParity(t *testing.T) {
	metrics, err := AnalyzePair(200.0, 50.0, 1550.0, 3.48, 1.45)
	if err != nil {
		t.Fatal(err)
	}
	if !closeEnough(metrics.CouplingCoefficientPerUM, 0.015593714868342372) ||
		!closeEnough(metrics.CouplingRatio, 0.49428770428966934) ||
		!closeEnough(metrics.IsolationDB, 3.0602019274692) {
		t.Fatalf("unexpected pair metrics: %#v", metrics)
	}
}

// TestAnalyzeBankAndPairs checks the number of near and far pairs in a bank and that a wider gap
// couples less.
func TestAnalyzeBankAndPairs(t *testing.T) {
	bank, err := AnalyzeBank(5, 200.0, 50.0, 1550.0, 3.48, 1.45)
	if err != nil {
		t.Fatal(err)
	}
	if bank.NumNearPairs != 4 || bank.NumFarPairs != 3 {
		t.Fatalf("unexpected bank counts: %#v", bank)
	}
	pairs, err := AnalyzePairs([]PairSpec{{0, 1, 200.0, 50.0}, {1, 2, 400.0, 50.0}}, 1550.0, 3.48, 1.45)
	if err != nil {
		t.Fatal(err)
	}
	if len(pairs) != 2 || pairs[0].CouplingRatio < pairs[1].CouplingRatio {
		t.Fatalf("unexpected pair ordering: %#v", pairs)
	}
}

// TestOnlyPresentNeighboursSetTheIsolation checks banks of one, two and three guides: a pair that a
// bank does not have changes neither its isolation nor its mean.
func TestOnlyPresentNeighboursSetTheIsolation(t *testing.T) {
	single, err := AnalyzeBank(1, 200, 200, 1550, 3.48, 1.45)
	if err != nil {
		t.Fatal(err)
	}
	if !single.CrosstalkSafe || single.NumNearPairs != 0 || single.NumFarPairs != 0 ||
		!math.IsInf(single.WorstIsolationDB, 1) || single.MeanCouplingRatio != 0 || single.MaxCouplingRatio != 0 {
		t.Fatalf("isolated guide: %#v", single)
	}
	two, err := AnalyzeBank(2, 200, 200, 1550, 3.48, 1.45)
	if err != nil {
		t.Fatal(err)
	}
	if !two.CrosstalkSafe || two.NumFarPairs != 0 || two.WorstIsolationDB != two.Adjacent.IsolationDB ||
		two.MaxCouplingRatio != two.Adjacent.CouplingRatio || two.MeanCouplingRatio != two.MaxCouplingRatio {
		t.Fatalf("one real pair: %#v", two)
	}
	three, err := AnalyzeBank(3, 200, 200, 1550, 3.48, 1.45)
	if err != nil {
		t.Fatal(err)
	}
	if three.CrosstalkSafe || three.WorstIsolationDB != three.NextNearest.IsolationDB ||
		three.MaxCouplingRatio != three.NextNearest.CouplingRatio {
		t.Fatalf("second neighbour present: %#v", three)
	}
	large, err := AnalyzeBank(math.MaxInt, 200, 200, 1550, 3.48, 1.45)
	if err != nil {
		t.Fatal(err)
	}
	near, far := float64(math.MaxInt-1), float64(math.MaxInt-2)
	want := (near*two.Adjacent.CouplingRatio + far*three.NextNearest.CouplingRatio) / (near + far)
	if large.MeanCouplingRatio != want {
		t.Fatalf("mean for largest bank: got %.17g, want %.17g", large.MeanCouplingRatio, want)
	}
}

// TestIndexContrast checks that a small difference of the two indices is used as it is.
func TestIndexContrast(t *testing.T) {
	for _, tc := range []struct{ gap, length, wavelength, core, clad, isolation float64 }{
		{10000.0, 0.5, 1550.0, math.Nextafter(1.45, 2), 1.45, 19.899117970202155},
		{10000.0, 0.5, 1550.0, 1.45000001, 1.45, 19.9588650514915},
		{10000.0, 0.5, 1550.0, 1.450001, 1.45, 20.496790473577267},
		{2e-306, 0.5, 1550.0, 1e308, 1.45, 26.929117048206642},
		{5e307, 0.5, 1550.0, 1e-307, 5e-308, 20.051058365528682},
		{0.02, 0.0005, 0.5, 3.48, 1.45, 16.992138939108894},
		{0.1, 0.0005, 0.5, 0.09, 0.04, 11.053984964651129},
	} {
		bank, err := AnalyzeBank(3, tc.gap, tc.length, tc.wavelength, tc.core, tc.clad)
		if err != nil {
			t.Fatal(err)
		}
		pairs, err := AnalyzePairs([]PairSpec{{0, 1, tc.gap, tc.length}}, tc.wavelength, tc.core, tc.clad)
		if err != nil {
			t.Fatal(err)
		}
		if !(math.Abs(bank.WorstIsolationDB-tc.isolation) < 1e-12) ||
			bank.CrosstalkSafe != (tc.isolation > 20) || pairs[0].IsolationDB != bank.WorstIsolationDB {
			t.Fatalf("core %.17g: %#v, %#v", tc.core, bank, pairs)
		}
	}
}

// TestFailClosedInputsAndIsolationCeiling checks the highest isolation of waveguides without a
// common length and the refusal of impossible geometries.
func TestFailClosedInputsAndIsolationCeiling(t *testing.T) {
	zero, err := AnalyzePair(200.0, 0.0, 1550.0, 3.48, 1.45)
	if err != nil || zero.IsolationDB != 300.0 {
		t.Fatalf("zero-length ceiling mismatch: %#v, %v", zero, err)
	}
	invalid := []struct {
		gap, length, wavelength, core, cladding float64
	}{
		{0, 0, math.Inf(1), 3.48, 1.45},
		{0, 0, math.SmallestNonzeroFloat64, 3.48, 1.45},
		{0, math.MaxFloat64, 1, 3.48, 1.45},
		{math.NaN(), 10.0, 1550.0, 3.48, 1.45},
		{200.0, -1.0, 1550.0, 3.48, 1.45},
		{200.0, 10.0, 0.0, 3.48, 1.45},
		{200.0, 10.0, 1550.0, 1.45, 1.45},
	}
	for _, value := range invalid {
		if _, err := AnalyzePair(value.gap, value.length, value.wavelength, value.core, value.cladding); err == nil {
			t.Fatalf("invalid input accepted: %#v", value)
		}
	}
	if _, err := AnalyzeBank(0, 200.0, 10.0, 1550.0, 3.48, 1.45); err == nil {
		t.Fatal("zero-waveguide bank accepted")
	}
	if _, err := AnalyzePairs([]PairSpec{{1, 1, 200.0, 10.0}}, 1550.0, 3.48, 1.45); err == nil {
		t.Fatal("self-pair accepted")
	}
}

// TestMaterialAndGeometryErrorsReturnNoPartialResults checks that one invalid value refuses the whole
// request.
func TestMaterialAndGeometryErrorsReturnNoPartialResults(t *testing.T) {
	if pairs, err := AnalyzePairs(nil, 1550, 3.48, 1.45); err != nil || len(pairs) != 0 {
		t.Fatalf("valid empty batch: %v, %v", pairs, err)
	}
	for _, indices := range [][2]float64{{math.NaN(), 1.45}, {0, 1.45}, {3.48, 0}, {3.48, math.Inf(1)}} {
		if pairs, err := AnalyzePairs(nil, 1550, indices[0], indices[1]); err == nil || pairs != nil {
			t.Fatalf("invalid material in an empty batch: %v, %v", pairs, err)
		}
	}
	for _, gap := range []float64{-1, math.MaxFloat64} {
		if _, err := AnalyzeBank(3, gap, 10, 1550, 3.48, 1.45); err == nil {
			t.Fatalf("bank accepted invalid or overflowing spacing %g", gap)
		}
	}
	first := PairSpec{0, 1, 0.02, 0.0005}
	for _, last := range []PairSpec{{1, 2, -1, 1}, {1, 2, 0, -1}, {1, 2, 0, math.MaxFloat64}} {
		if pairs, err := AnalyzePairs([]PairSpec{first, last}, 1, 3.48, 1.45); err == nil || pairs != nil {
			t.Fatalf("batch with invalid final pair %+v: %v, %v", last, pairs, err)
		}
	}
}

// BenchmarkAnalyzePairs measures the analysis of 4,096 pairs and logs the first result.
func BenchmarkAnalyzePairs(b *testing.B) {
	pairs := make([]PairSpec, 4096)
	for index := range pairs {
		pairs[index] = PairSpec{
			index,
			index + 1,
			180.0 + float64(index%64),
			8.0 + float64(index%17),
		}
	}
	first, err := AnalyzePair(180.0, 8.0, 1550.0, 3.48, 1.45)
	if err != nil {
		b.Fatal(err)
	}
	b.Logf(
		"GO_FIRST %.17g %.17g %.17g",
		first.CouplingCoefficientPerUM,
		first.CouplingRatio,
		first.IsolationDB,
	)
	b.ResetTimer()
	for iteration := 0; iteration < b.N; iteration++ {
		if _, err := AnalyzePairs(pairs, 1550.0, 3.48, 1.45); err != nil {
			b.Fatal(err)
		}
	}
}
