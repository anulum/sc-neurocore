// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Evolution results and numeric checks before JSON encoding

package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
)

// toOut copies the reported genes of an accepted genome.
func toOut(g *Genome) GenomeOut {
	return GenomeOut{
		GenomeID: g.GenomeID, ParentID: g.ParentID, Generation: g.Generation,
		NumNeurons: g.Topology.NumNeurons, NumLayers: g.Topology.NumLayers,
		Connectivity: g.Topology.Connectivity, BitstreamLength: g.Topology.BitstreamLength,
		TauFast: g.Neuron.TauFast, TauWork: g.Neuron.TauWork, TauDeep: g.Neuron.TauDeep,
	}
}

// finite reports whether a value is representable as a JSON number.
func finite(value float64) bool {
	return !math.IsInf(value, 0) && !math.IsNaN(value)
}

// check names the first non-finite statistic in reporting order.
func (row GenerationStats) check() error {
	if !finite(row.BestFitness) {
		return fmt.Errorf("non-finite best_fitness at generation %d", row.Generation)
	}
	if !finite(row.MeanFitness) {
		return fmt.Errorf("non-finite mean_fitness at generation %d", row.Generation)
	}
	if !finite(row.Diversity) {
		return fmt.Errorf("non-finite diversity at generation %d", row.Generation)
	}
	return nil
}

// Encode writes one complete JSON result. Check the numeric fields before writing
// so that a failed run identifies its generation and leaves the output empty.
func (result *EvolveResult) Encode(w io.Writer) error {
	for _, genomes := range [][]GenomeOut{result.FinalPopulation, result.HallOfFame, result.ParetoFrontOut} {
		for _, g := range genomes {
			if !finite(g.Connectivity) || !finite(g.TauFast) || !finite(g.TauWork) || !finite(g.TauDeep) {
				return fmt.Errorf("non-finite genome at generation %d", g.Generation)
			}
		}
	}
	for _, row := range result.StatsPerGeneration {
		if err := row.check(); err != nil {
			return err
		}
	}
	for _, row := range result.Lineage {
		if !finite(row.Fitness) {
			return fmt.Errorf("non-finite lineage.fitness at generation %d", row.Generation)
		}
	}
	return json.NewEncoder(w).Encode(result)
}
