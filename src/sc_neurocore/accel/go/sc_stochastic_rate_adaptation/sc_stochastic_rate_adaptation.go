// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

// Package main exports one step of the project's stochastic neuron with rate adaptation through a C
// shared library.
package main

/*
#include <stdint.h>
typedef struct { double a; int32_t event; int32_t status; } sc_sra_out;
*/
import "C"
import (
	"math"

	"github.com/anulum/sc-neurocore/accel/services"
)

// sc_sra_step advances one sample. Status -1 says that the model refuses the configuration, the current, the
// uniform or a state within the step; the adaptation is then the one that was given.
//
//export sc_sra_step
func sc_sra_step(a, fMax, beta, iHalf, tauA, deltaA, dt, current, uniform C.double) C.sc_sra_out {
	s := services.SCStochasticRateAdaptationNeuronState{A: float64(a), FMax: float64(fMax), Beta: float64(beta), IHalf: float64(iHalf), TauA: float64(tauA), DeltaA: float64(deltaA), Dt: float64(dt), Rng: float64(uniform)}
	drive := float64(current)
	if !s.Valid() || math.IsNaN(drive) || math.IsInf(drive, 0) {
		return C.sc_sra_out{a: a, status: -1}
	}
	next, probability, ok := s.RK4Candidate(drive)
	if !ok {
		return C.sc_sra_out{a: a, status: -1}
	}
	event := C.int32_t(0)
	if s.Rng < probability {
		event = 1
	}
	return C.sc_sra_out{a: C.double(next), event: event}
}
func main() {}
