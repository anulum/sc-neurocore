// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Measured FPGA model evaluation

//! Evaluate independently validated FPGA resource and timing envelopes.

/// Granularity used to fit embedded memory on a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MemoryUnit {
    Block,
    HalfBlock,
}

/// Fit coefficients for a single measured graph domain and device.
#[derive(Clone, Copy)]
pub(super) struct FpgaCalibrationModel<'a> {
    pub memory_unit: MemoryUnit,
    pub reference_clock_mhz: u32,
    pub logic: &'a [f64],
    pub registers: &'a [f64],
    pub memory_units: &'a [f64],
    pub dsps: &'a [f64],
    pub internal_period_ns: Option<&'a [f64]>,
}

/// Rounded resource bounds and an optional effective internal period.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FpgaResourceBounds {
    /// Upper bound for logic in the reported device's unit.
    pub logic: u32,
    /// Upper bound for flip-flops and registers.
    pub registers: u32,
    /// Upper bound for embedded memory in the reported device's unit.
    pub memory_blocks: f64,
    /// Upper bound for mapped DSP blocks.
    pub dsps: u32,
    /// Upper bound for the effective internal period at the measured clock.
    pub internal_period_ns: Option<f64>,
}

impl FpgaCalibrationModel<'_> {
    /// Evaluate a graph already admitted to this device's measured domain.
    ///
    /// Resource counts round up to physical allocation units. Timing is
    /// available at the same constraint used to route the calibration corpus.
    pub(super) fn evaluate(
        &self,
        features: &[f64],
        path_features: Option<&[f64]>,
        requested_clock_mhz: u32,
    ) -> Option<FpgaResourceBounds> {
        if self.reference_clock_mhz == 0 || requested_clock_mhz == 0 {
            return None;
        }
        let units_per_block = match self.memory_unit {
            MemoryUnit::Block => 1.0,
            MemoryUnit::HalfBlock => 2.0,
        };
        let path_features = path_features.unwrap_or(features);
        let internal_period_ns = match self.internal_period_ns {
            Some(coefficients) if requested_clock_mhz == self.reference_clock_mhz => {
                Some(evaluate(path_features, coefficients).filter(|period| *period > 0.0)?)
            }
            _ => None,
        };
        Some(FpgaResourceBounds {
            logic: resource_bound(path_features, self.logic)?,
            registers: resource_bound(features, self.registers)?,
            memory_blocks: f64::from(resource_bound(features, self.memory_units)?)
                / units_per_block,
            dsps: resource_bound(features, self.dsps)?,
            internal_period_ns,
        })
    }
}

fn resource_bound(features: &[f64], coefficients: &[f64]) -> Option<u32> {
    let rounded = evaluate(features, coefficients)?.ceil();
    (rounded <= f64::from(u32::MAX)).then_some(rounded as u32)
}

fn evaluate(features: &[f64], coefficients: &[f64]) -> Option<f64> {
    if features.len() != coefficients.len() || features.is_empty() {
        return None;
    }
    // A compensated sum retains small terms before rounding the resource bound.
    let mut sum = 0.0_f64;
    let mut correction = 0.0;
    for (&feature, &coefficient) in features.iter().zip(coefficients) {
        let term = feature * coefficient;
        if !term.is_finite() || feature < 0.0 || coefficient < 0.0 {
            return None;
        }
        let combined = sum + term;
        correction += if sum >= term {
            (sum - combined) + term
        } else {
            (term - combined) + sum
        };
        sum = combined;
    }
    let estimate = sum + correction;
    (estimate.is_finite() && estimate >= 0.0).then_some(estimate)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WORD: &[f64] = &[1.0, 8.0];

    fn test_model(memory_unit: MemoryUnit) -> FpgaCalibrationModel<'static> {
        FpgaCalibrationModel {
            memory_unit,
            reference_clock_mhz: 100,
            logic: &[0.2, 1.0],
            registers: &[0.0, 0.0],
            memory_units: &[0.5, 0.0],
            dsps: &[0.0, 0.0],
            internal_period_ns: Some(&[1.5, 0.5]),
        }
    }

    #[test]
    fn modeled_resources_round_to_native_units() {
        let ecp5 = test_model(MemoryUnit::Block).evaluate(WORD, None, 100);
        let zynq = test_model(MemoryUnit::HalfBlock).evaluate(WORD, None, 100);
        assert_eq!(
            ecp5,
            Some(FpgaResourceBounds {
                logic: 9,
                registers: 0,
                memory_blocks: 1.0,
                dsps: 0,
                internal_period_ns: Some(5.5),
            })
        );
        assert_eq!(zynq.expect("valid resource bound").memory_blocks, 0.5);
    }

    #[test]
    fn timing_requires_a_bound_at_the_requested_constraint() {
        let mut model = test_model(MemoryUnit::HalfBlock);
        let at_other_clock = model.evaluate(WORD, None, 200).expect("resource bound");
        assert_eq!(at_other_clock.internal_period_ns, None);
        model.internal_period_ns = None;
        let untimed = model.evaluate(WORD, None, 100).expect("resource bound");
        assert_eq!(untimed, at_other_clock);
        assert_eq!(model.evaluate(WORD, None, 0), None);
    }

    #[test]
    fn invalid_coefficients_cannot_produce_plausible_numbers() {
        let mut model = test_model(MemoryUnit::Block);
        for coefficients in [&[1.0][..], &[0.0, -1.0], &[f64::NAN, 1.0], &[1e12, 1.0]] {
            model.logic = coefficients;
            assert_eq!(model.evaluate(WORD, None, 100), None);
        }
        assert_eq!(evaluate(&[-1.0, 3.0], &[1.0, 1.0]), None);
        assert_eq!(
            evaluate(&[1.0; 3], &[9_007_199_254_740_992.0, 1.0, 1.0]),
            Some(9_007_199_254_740_994.0)
        );
    }
}
