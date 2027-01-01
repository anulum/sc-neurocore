// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Go unit tests for evo runner.

package main

import (
	"bytes"
	"encoding/json"
	"math"
	"testing"
)

// TestXorShift64Determinism compares the first two numbers of the generator with those of the
// Python version for the same seed.
func TestXorShift64Determinism(t *testing.T) {
	r := newXorShift64(7)
	// Reference values from the Python XorShift64 fixed-seed configuration in
	// tests/test_evo_substrate/multilang_parity_support.py.
	if v := r.nextU64(); v != 7575888327 {
		t.Fatalf("first state = %d, want 7575888327", v)
	}
	if v := r.nextU64(); v != 8070950887952051652 {
		t.Fatalf("second state = %d, want 8070950887952051652", v)
	}
}

// TestXorShift64ZeroSeedFallback checks that a zero seed, from which the generator could not leave
// zero, is replaced.
func TestXorShift64ZeroSeedFallback(t *testing.T) {
	r := newXorShift64(0)
	if r.state != 0xDEADBEEFCAFEBABE {
		t.Fatalf("zero-seed fallback = %x, want DEADBEEFCAFEBABE", r.state)
	}
}

// TestXorShift64UniformInUnitInterval checks that 10,000 uniform numbers lie in [0, 1).
func TestXorShift64UniformInUnitInterval(t *testing.T) {
	r := newXorShift64(42)
	for i := 0; i < 10_000; i++ {
		v := r.nextF64()
		if v < 0.0 || v >= 1.0 {
			t.Fatalf("nextF64 produced %g outside [0,1)", v)
		}
	}
}

// TestGenomeVectorRoundtrip checks that one gene of each group survives the way to a vector and
// back.
func TestGenomeVectorRoundtrip(t *testing.T) {
	g := defaultGenome()
	g.Topology.NumNeurons = 64
	g.Neuron.TauFast = 7.5
	g.Plasticity.StdpLr = 0.02
	v := g.toVector()
	back := fromVector(&v, g.Generation)
	if back.Topology.NumNeurons != 64 {
		t.Fatalf("num_neurons roundtrip = %d, want 64", back.Topology.NumNeurons)
	}
	if math.Abs(back.Neuron.TauFast-7.5) > 1e-12 {
		t.Fatalf("tau_fast roundtrip = %g, want 7.5", back.Neuron.TauFast)
	}
	if math.Abs(back.Plasticity.StdpLr-0.02) > 1e-12 {
		t.Fatalf("stdp_lr roundtrip = %g, want 0.02", back.Plasticity.StdpLr)
	}
}

// TestGenomeIDIs12HexChars checks that equal genomes get the same identifier of twelve characters.
func TestGenomeIDIs12HexChars(t *testing.T) {
	g1 := defaultGenome()
	g2 := defaultGenome()
	g1.computeID()
	g2.computeID()
	if g1.GenomeID != g2.GenomeID {
		t.Fatalf("same default genome produced different ids: %q vs %q", g1.GenomeID, g2.GenomeID)
	}
	if len(g1.GenomeID) != 12 {
		t.Fatalf("id length = %d, want 12", len(g1.GenomeID))
	}
}

// TestFitnessMatchesPythonReferenceFormula compares the three scores of one genome with the values
// of the Python formula.
func TestFitnessMatchesPythonReferenceFormula(t *testing.T) {
	g := defaultGenome()
	g.Topology.NumNeurons = 32
	g.Topology.NumLayers = 2
	g.Topology.BitstreamLength = 256
	spec := FitnessSpec{
		AccuracyBias: 0.5, AccuracyNeuronCoef: 0.01,
		WAccuracy: 0.5, WEnergy: 0.3, WLatency: 0.2,
	}
	f := evaluateFitness(&spec, &g)
	if math.Abs(f.Accuracy-0.51) > 1e-9 {
		t.Fatalf("accuracy = %g, want 0.51", f.Accuracy)
	}
	if math.Abs(f.EnergyScore-0.859375) > 1e-9 {
		t.Fatalf("energy = %g, want 0.859375", f.EnergyScore)
	}
	if math.Abs(f.LatencyScore-0.8) > 1e-9 {
		t.Fatalf("latency = %g, want 0.8", f.LatencyScore)
	}
}

// TestFormalSafetyGuardRejectsOversizedGenomes checks that a network with too many neurons is
// rejected and counted.
func TestFormalSafetyGuardRejectsOversizedGenomes(t *testing.T) {
	guard := &FormalSafetyGuard{Bounds: SafetyBounds{
		MaxNeurons: 1024, MinNeurons: 4, MaxLayers: 16,
		MaxBitstream: 4096, MinBitstream: 32, MaxConnectivity: 1.0,
	}}
	g := defaultGenome()
	g.Topology.NumNeurons = 4096
	if guard.check(&g) {
		t.Fatalf("guard accepted oversized genome")
	}
	if guard.Rejected != 1 {
		t.Fatalf("rejected counter = %d, want 1", guard.Rejected)
	}
}

// populationConfig supplies the same small population to the runner contracts.
func populationConfig() *EvolveConfig {
	return &EvolveConfig{
		Seed: 11, PopSize: 8, NGenerations: 5,
		Elitism: 1, SurvivalFraction: 0.5, TournamentSize: 3,
		CrossoverProb: 0.3, MaxAge: 20, HallOfFameSize: 5,
		StagnationGens: 10, ExtinctionKillFraction: 0.9,
		Mutation: MutationConfig{
			PointRate: 0.2, PointSigma: 0.05,
			StructuralRate: 0.05, DuplicationRate: 0.01,
			SwapRate: 0.02, MaxNeurons: 1024, MinNeurons: 4,
		},
		Fitness: FitnessSpec{
			AccuracyBias: 0.5, AccuracyNeuronCoef: 0.01,
			WAccuracy: 0.5, WEnergy: 0.3, WLatency: 0.2,
		},
		SafetyBoundsCfg: SafetyBounds{
			MaxNeurons: 1024, MinNeurons: 4, MaxLayers: 16,
			MaxBitstream: 4096, MinBitstream: 32, MaxConnectivity: 1.0,
		},
		IndustrialMode: true,
	}
}

// TestEvolveRunIsDeterministic compares the descendants of two seeded runs.
func TestEvolveRunIsDeterministic(t *testing.T) {
	cfg := populationConfig()
	a, err := EvolveRun(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, err := EvolveRun(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if a.TotalReplications != b.TotalReplications {
		t.Fatalf("total_replications diverges: %d vs %d", a.TotalReplications, b.TotalReplications)
	}
	if len(a.FinalPopulation) != len(b.FinalPopulation) {
		t.Fatalf("final population size diverges")
	}
	for i := range a.FinalPopulation {
		if a.FinalPopulation[i].GenomeID != b.FinalPopulation[i].GenomeID {
			t.Fatalf("genome %d diverges: %q vs %q", i, a.FinalPopulation[i].GenomeID, b.FinalPopulation[i].GenomeID)
		}
	}
}

// TestEvolveRunRefusesTheFirstInvalidGeneration checks both visible and omitted genes.
func TestEvolveRunRefusesTheFirstInvalidGeneration(t *testing.T) {
	cfg := populationConfig()
	cfg.PopSize, cfg.NGenerations, cfg.IndustrialMode = 4, 4, false
	cfg.CrossoverProb = 0
	cfg.Fitness = FitnessSpec{AccuracyBias: 1e100, WAccuracy: 1}
	cfg.Mutation = MutationConfig{PointRate: 0.05, MinNeurons: 4, MaxNeurons: 1024}
	for _, test := range []struct {
		seed    uint64
		sigma   float64
		message string
	}{
		{2, 1e308, "non-finite genome at generation 1"},
		{43, 1e306, "non-finite genome at generation 1"},
		{9, 1e308, "non-finite genome at generation 2"},
	} {
		cfg.Seed, cfg.Mutation.PointSigma = test.seed, test.sigma
		result, err := EvolveRun(cfg)
		if err == nil || err.Error() != test.message || len(result.StatsPerGeneration) != 0 {
			t.Fatalf("seed %d sigma %g: got %v, want %s without partial statistics", test.seed, test.sigma, err, test.message)
		}
	}
	cfg.Fitness.AccuracyBias = 1e308
	if _, err := EvolveRun(cfg); err == nil || err.Error() != "non-finite mean_fitness at generation 1" {
		t.Fatalf("a later bad gene must not mask an overflowing mean: %v", err)
	}
}

// TestResultEncodingRequiresFiniteFields exercises each group of numeric fields.
func TestResultEncodingRequiresFiniteFields(t *testing.T) {
	for _, test := range []struct {
		field string
		run   EvolveResult
	}{
		{"best_fitness", EvolveResult{StatsPerGeneration: []GenerationStats{{Generation: 2, BestFitness: math.Inf(1)}}}},
		{"mean_fitness", EvolveResult{StatsPerGeneration: []GenerationStats{{Generation: 2, MeanFitness: math.Inf(-1)}}}},
		{"diversity", EvolveResult{StatsPerGeneration: []GenerationStats{{Generation: 2, Diversity: math.NaN()}}}},
		{"lineage.fitness", EvolveResult{Lineage: []LineageRecord{{Generation: 2, Fitness: math.NaN()}}}},
		{"genome", EvolveResult{FinalPopulation: []GenomeOut{{Generation: 2, TauDeep: math.Inf(1)}}}},
		{"genome", EvolveResult{HallOfFame: []GenomeOut{{Generation: 2, TauWork: math.Inf(1)}}}},
		{"genome", EvolveResult{ParetoFrontOut: []GenomeOut{{Generation: 2, TauFast: math.NaN()}}}},
		{"genome", EvolveResult{FinalPopulation: []GenomeOut{{Generation: 2, Connectivity: math.NaN()}}}},
	} {
		var out bytes.Buffer
		err := test.run.Encode(&out)
		if err == nil || err.Error() != "non-finite "+test.field+" at generation 2" || out.Len() != 0 {
			t.Fatalf("field %s: error %v, output %q", test.field, err, out.String())
		}
	}
	var out bytes.Buffer
	g := defaultGenome()
	valid := EvolveResult{
		StatsPerGeneration: []GenerationStats{{Generation: 1, BestFitness: 1e100, MeanFitness: 1e100}},
		FinalPopulation:    []GenomeOut{toOut(&g)},
		Lineage:            []LineageRecord{{Fitness: 1e100}},
	}
	if err := valid.Encode(&out); err != nil {
		t.Fatal(err)
	}
	var decoded EvolveResult
	if err := json.Unmarshal(out.Bytes(), &decoded); err != nil {
		t.Fatal(err)
	}
	if len(decoded.StatsPerGeneration) != 1 || decoded.StatsPerGeneration[0] != valid.StatsPerGeneration[0] {
		t.Fatalf("lost generation statistics in %s", out.String())
	}
}

// TestLargeTopologyCannotBypassSelection exercises counts that overflow an unchecked cast.
func TestLargeTopologyCannotBypassSelection(t *testing.T) {
	cfg := populationConfig()
	cfg.PopSize, cfg.IndustrialMode, cfg.CrossoverProb = 4, false, 0
	cfg.Fitness = FitnessSpec{AccuracyBias: 1e100, WAccuracy: 1}
	cfg.Mutation = MutationConfig{PointRate: 0.05, PointSigma: 1e100, MinNeurons: 4, MaxNeurons: 1024}
	for _, test := range []struct {
		seed     uint64
		steps    int
		rejected int64
	}{{25, 3, 1}, {41, 4, 1}, {17, 3, 3}} {
		cfg.Seed, cfg.NGenerations = test.seed, test.steps
		result, err := EvolveRun(cfg)
		if err != nil {
			t.Fatal(err)
		}
		if result.SafetyRejected != test.rejected || result.TotalReplications != int64(2*test.steps)-test.rejected {
			t.Fatalf("seed %d: got %d rejections and %d births", test.seed, result.SafetyRejected, result.TotalReplications)
		}
		for _, member := range result.FinalPopulation {
			bounds := cfg.SafetyBoundsCfg
			if member.NumNeurons < bounds.MinNeurons || member.NumNeurons > bounds.MaxNeurons ||
				member.NumLayers < 1 || member.NumLayers > bounds.MaxLayers ||
				member.BitstreamLength < bounds.MinBitstream || member.BitstreamLength > bounds.MaxBitstream {
				t.Fatalf("seed %d: invalid topology %+v", test.seed, member)
			}
		}
	}
}

// TestMutationCountsStayInRange forces both kinds of topology edit through the runner.
func TestMutationCountsStayInRange(t *testing.T) {
	cfg := populationConfig()
	cfg.PopSize, cfg.NGenerations, cfg.CrossoverProb = 4, 1, 0
	for _, test := range []struct {
		rates           MutationConfig
		neurons, layers int32
	}{
		{MutationConfig{StructuralRate: 1, MinNeurons: 15, MaxNeurons: 15}, 15, 2},
		{MutationConfig{DuplicationRate: 1, MinNeurons: 4, MaxNeurons: 23}, 23, 3},
	} {
		cfg.Mutation = test.rates
		result, err := EvolveRun(cfg)
		if err != nil {
			t.Fatal(err)
		}
		if result.SafetyChecked != 2 || result.SafetyRejected != 0 || result.TotalReplications != 2 || len(result.FinalPopulation) != 4 {
			t.Fatalf("expected two survivors and two births, got %+v", result)
		}
		for _, child := range result.FinalPopulation[2:] {
			if child.NumNeurons != test.neurons || child.NumLayers != test.layers || child.Generation != 1 {
				t.Fatalf("want %d neurons and %d layers in the first generation, got %+v", test.neurons, test.layers, child)
			}
		}
	}
}

// TestAGenomeStandsOnceAmongTheBest enters one genome again and again.
func TestAGenomeStandsOnceAmongTheBest(t *testing.T) {
	organism := func(id string, composite, accuracy, latency float64) *Organism {
		return &Organism{
			Genome:  Genome{GenomeID: id},
			Fitness: &FitnessResult{Composite: composite, Accuracy: accuracy, LatencyScore: latency},
		}
	}
	hall := &HallOfFame{MaxSize: 2}
	for _, step := range []struct {
		id      string
		fitness float64
		entered bool
	}{{"a", 0.5, true}, {"a", 0.4, false}, {"a", 0.5, false}, {"a", 0.7, true}, {"b", 0.1, true}, {"c", 0.05, false}} {
		if got := hall.update(organism(step.id, step.fitness, 0, 0)); got != step.entered {
			t.Fatalf("hall took %s at %g: %t", step.id, step.fitness, got)
		}
	}
	if len(hall.Entries) != 2 || hall.Entries[0].Fitness != 0.7 || hall.Entries[1].Genome.GenomeID != "b" {
		t.Fatalf("hall holds %v", hall.Entries)
	}
	front := &ParetoFront{}
	for _, step := range []struct {
		organism *Organism
		entered  bool
		size     int
	}{
		{organism("a", 0, 0.5, 0), true, 1},
		{organism("b", 0, 0.4, 0.9), true, 2},
		{organism("a", 0, 0.5, 0), true, 2},
		{organism("a", 0, 0.3, 0), false, 1},
	} {
		if got := front.update(step.organism); got != step.entered || len(front.Front) != step.size {
			t.Fatalf("front took %v: %t, size %d", step.organism.Fitness, got, len(front.Front))
		}
	}
}

// TestSurvivorsOfAnExtinctionHaveAWholeWindow checks nine generations without progress.
func TestSurvivorsOfAnExtinctionHaveAWholeWindow(t *testing.T) {
	detector := &ExtinctionDetector{StagnationGens: 3}
	for generation := 1; generation <= 9; generation++ {
		if got := detector.check(0.5); got != (generation%3 == 0) {
			t.Fatalf("generation %d: %t", generation, got)
		}
	}
	if detector.ExtinctionCount != 3 {
		t.Fatalf("extinctions = %d, want 3", detector.ExtinctionCount)
	}
}
