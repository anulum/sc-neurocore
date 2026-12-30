// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Coupling between parallel waveguides

//! Geometric crosstalk at a fixed wavelength and refractive index contrast.

use super::{CrosstalkBankResult, CrosstalkPairResult};
use rayon::prelude::*;
use std::f64::consts::PI;

/// The wavelength and refractive index contrast shared by all pairs of a material.
#[derive(Clone, Copy, Debug)]
pub struct WaveguideMaterial {
    wavelength_nm: f64,
    contrast: f64,
}

impl WaveguideMaterial {
    /// Derive the transverse index contrast at a wavelength in nm.
    ///
    /// # Errors
    ///
    /// Refuses nonpositive or nonfinite inputs, wavelengths that vanish in micrometres,
    /// and a core index at or below the cladding index.
    pub fn new(
        wavelength_nm: f64,
        core_index: f64,
        cladding_index: f64,
    ) -> Result<Self, &'static str> {
        if !wavelength_nm.is_finite() || wavelength_nm * 1e-3 <= 0.0 {
            return Err("wavelength_nm must be finite and positive in micrometres");
        }
        if !core_index.is_finite() || core_index <= 0.0 {
            return Err("core_index must be finite and positive");
        }
        if !cladding_index.is_finite() || cladding_index <= 0.0 {
            return Err("cladding_index must be finite and positive");
        }
        if core_index <= cladding_index {
            return Err("core_index must be greater than cladding_index");
        }

        // Factor n_core² - n_clad² before scaling. Even one step above the
        // cladding index contributes to the decay length.
        let relative = (core_index - cladding_index) / core_index;
        let contrast = core_index * (relative * (1.0 + cladding_index / core_index)).sqrt();
        Ok(Self {
            wavelength_nm,
            contrast,
        })
    }

    /// Scale down an index contrast of at least one. When scaling up, divide the smaller factor first.
    /// A decay length may overflow even when the dimensionless exponent is near one.
    #[inline]
    fn coefficient(&self, gap_nm: f64) -> f64 {
        let divide_gap = if self.wavelength_nm >= 1.0 {
            self.contrast < 1.0
        } else {
            gap_nm < self.contrast
        };
        let scaled = if divide_gap {
            (gap_nm / self.wavelength_nm) * self.contrast
        } else {
            (self.contrast / self.wavelength_nm) * gap_nm
        };
        let dn_eff = 0.1 * (-std::f64::consts::TAU * scaled).exp();
        PI * dn_eff / (self.wavelength_nm * 1e-3)
    }

    /// Return coupling per micrometre, transferred power fraction and isolation in dB.
    #[inline]
    fn pair(&self, gap_nm: f64, length_um: f64) -> (f64, f64, f64) {
        let kappa = self.coefficient(gap_nm);
        let ratio = (kappa * length_um).sin().powi(2);
        let isolation = if ratio < 1.0e-15 {
            300.0
        } else {
            -10.0 * ratio.log10()
        };
        (kappa, ratio, isolation)
    }

    /// Reject an unrepresentable phase before any worker or batch output is started.
    fn check_dimensions(&self, gap_nm: f64, length_um: f64) -> Result<(), &'static str> {
        if !gap_nm.is_finite() || gap_nm < 0.0 {
            return Err("gap_nm must be finite and non-negative");
        }
        if !length_um.is_finite() || length_um < 0.0 {
            return Err("coupling_length_um must be finite and non-negative");
        }
        // For longer wavelengths even the zero-gap coefficient is at most one.
        if self.wavelength_nm * 1e-3 < PI * 0.1
            && !(self.coefficient(gap_nm) * length_um).is_finite()
        {
            return Err("coupling phase must be finite");
        }
        Ok(())
    }

    /// Report both spacings and aggregate only neighbour classes present in this bank.
    ///
    /// # Errors
    ///
    /// Refuses an empty bank, negative dimensions and any dimension, doubled gap
    /// or coupling phase outside the finite range.
    pub fn analyse_bank(
        &self,
        num_waveguides: usize,
        gap_nm: f64,
        coupling_length_um: f64,
    ) -> Result<CrosstalkBankResult, &'static str> {
        if num_waveguides == 0 {
            return Err("num_waveguides must be at least one");
        }
        self.check_dimensions(gap_nm, coupling_length_um)?;
        self.check_dimensions(2.0 * gap_nm, coupling_length_um)?;
        let (_, near_ratio, near_iso) = self.pair(gap_nm, coupling_length_um);
        let (_, far_ratio, far_iso) = self.pair(2.0 * gap_nm, coupling_length_um);
        let num_near = num_waveguides.saturating_sub(1);
        let num_far = num_waveguides.saturating_sub(2);
        let total_pairs = num_near as u128 + num_far as u128;
        let (worst_iso, mean_ratio, max_ratio) = if total_pairs == 0 {
            (f64::INFINITY, 0.0, 0.0)
        } else if num_far == 0 {
            (near_iso, near_ratio, near_ratio)
        } else {
            let worst = near_iso.min(far_iso);
            let mean = ((num_near as f64) * near_ratio + (num_far as f64) * far_ratio)
                / (total_pairs as f64);
            let mx = near_ratio.max(far_ratio);
            (worst, mean, mx)
        };

        Ok(CrosstalkBankResult {
            num_waveguides,
            num_near_pairs: num_near,
            num_far_pairs: num_far,
            gap_nm,
            coupling_length_um,
            adjacent_coupling_ratio: near_ratio,
            adjacent_isolation_db: near_iso,
            next_nearest_coupling_ratio: far_ratio,
            next_nearest_isolation_db: far_iso,
            worst_isolation_db: worst_iso,
            mean_coupling_ratio: mean_ratio,
            max_coupling_ratio: max_ratio,
            crosstalk_safe: worst_iso > 20.0,
        })
    }

    /// Evaluate each (first index, second index, gap in nm, length in µm) in input order.
    ///
    /// # Errors
    ///
    /// Refuses self-pairs, negative dimensions and nonfinite dimensions or phases.
    pub fn analyse_pairs(
        &self,
        pairs: &[(usize, usize, f64, f64)],
    ) -> Result<Vec<CrosstalkPairResult>, &'static str> {
        self.check_pairs(pairs)?;
        Ok(self.evaluate_pairs(pairs))
    }

    /// Check the whole request before the binding starts the worker pool.
    pub(super) fn check_pairs(
        &self,
        pairs: &[(usize, usize, f64, f64)],
    ) -> Result<(), &'static str> {
        for &(a, b, gap, len) in pairs {
            if a == b {
                return Err("a pair must name distinct waveguides");
            }
            self.check_dimensions(gap, len)?;
        }
        Ok(())
    }

    /// Compute the metrics after the geometry and the worker pool have been checked.
    pub(super) fn evaluate_pairs(
        &self,
        pairs: &[(usize, usize, f64, f64)],
    ) -> Vec<CrosstalkPairResult> {
        if pairs.is_empty() {
            return Vec::new();
        }
        pairs
            .par_iter()
            .map(|&(a, b, gap, len)| {
                let (kappa, ratio, iso) = self.pair(gap, len);
                CrosstalkPairResult {
                    index_a: a,
                    index_b: b,
                    gap_nm: gap,
                    coupling_length_um: len,
                    coupling_coefficient_per_um: kappa,
                    coupling_ratio: ratio,
                    isolation_db: iso,
                }
            })
            .collect()
    }
}
