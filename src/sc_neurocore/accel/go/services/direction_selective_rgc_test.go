// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests of the Go direction-selective ganglion cell

package services

import (
	"math"
	"testing"
)

func exactRGCVoltage(v, drive, tau, dt float64) float64 {
	return drive + (v-drive)*math.Exp(-dt/tau)
}

// TestDirectionSelectiveRGCExactMembraneRelaxation compares the voltage and the surround after one
// step with the exact relaxation written out in the test.
func TestDirectionSelectiveRGCExactMembraneRelaxation(t *testing.T) {
	cell := NewDirectionSelectiveRGC()
	cell.Tau = 7.0
	cell.Theta = 100.0
	cell.Dt = 1.25
	cell.WCentre = 1.4
	cell.WSurround = 0.2
	cell.V = 0.35
	expectedSurround := 0.9*cell.Surround + 0.1*0.5
	expectedDrive := cell.WCentre*(2.0-cell.PrevIntensity) - cell.WSurround*expectedSurround
	expectedV := exactRGCVoltage(cell.V, expectedDrive, cell.Tau, cell.Dt)

	spike, err := cell.StepRF(2.0, 0.5)
	if err != nil {
		t.Fatalf("StepRF returned error: %v", err)
	}
	if spike != 0 {
		t.Fatalf("unexpected spike %d", spike)
	}
	if math.Abs(cell.V-expectedV) > 1e-12 || math.Abs(cell.Surround-expectedSurround) > 1e-12 || cell.PrevIntensity != 2.0 {
		t.Fatalf("unexpected state: %+v expected v=%g surround=%g", cell, expectedV, expectedSurround)
	}
}

// TestDirectionSelectiveRGCInvalidDrivePreservesState checks that an intensity that is no number is
// refused and changes nothing.
func TestDirectionSelectiveRGCInvalidDrivePreservesState(t *testing.T) {
	cell := NewDirectionSelectiveRGC()
	before := *cell
	if _, err := cell.StepRF(math.NaN(), 0.0); err == nil {
		t.Fatal("expected invalid intensity error")
	}
	if *cell != before {
		t.Fatalf("state mutated after invalid drive")
	}
}

// TestDirectionSelectiveRGCCorruptStatePreservesState checks that an infinite surround is refused
// and changes nothing.
func TestDirectionSelectiveRGCCorruptStatePreservesState(t *testing.T) {
	cell := NewDirectionSelectiveRGC()
	cell.Surround = math.Inf(1)
	before := *cell
	if _, err := cell.StepRF(1.0, 0.0); err == nil {
		t.Fatal("expected corrupt state error")
	}
	if *cell != before {
		t.Fatalf("state mutated after corrupt state")
	}
}
