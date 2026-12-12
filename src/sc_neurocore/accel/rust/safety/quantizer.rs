// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Rust safety for quantizer

//! Independent fixed-point range checks for the compiler's signed weight formats.

/// Signed format with the sign included in the integer width.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QFormat {
    /// Number of bits above the binary point, including the sign.
    pub integer_bits: f64,
    /// Number of fractional bits.
    pub fraction_bits: f64,
}

impl Default for QFormat {
    fn default() -> Self {
        Self::new()
    }
}

impl QFormat {
    /// Use the compiler's default Q8.8 format.
    pub const fn new() -> Self {
        Self {
            integer_bits: 8.0,
            fraction_bits: 8.0,
        }
    }

    /// Return the sign-inclusive storage width.
    pub fn total_bits(&self) -> f64 {
        self.integer_bits + self.fraction_bits
    }

    /// Return the number of codes per unit, or NaN for malformed geometry.
    pub fn scale(&self) -> f64 {
        if !validate_quantizer(self) {
            return f64::NAN;
        }
        2.0_f64.powi(self.fraction_bits as i32)
    }

    /// Return the exact negative rail, or NaN for malformed geometry.
    pub fn min_val(&self) -> f64 {
        if !validate_quantizer(self) {
            return f64::NAN;
        }
        -2.0_f64.powi(self.integer_bits as i32 - 1)
    }

    /// Return the largest binary64 input below the sign bit and inside the format.
    pub fn max_val(&self) -> f64 {
        let limit = -self.min_val();
        (limit - self.scale().recip()).min(limit.next_down())
    }

    /// Parse a sign-inclusive Q label and reject widths outside signed 64-bit storage.
    pub fn from_string(fmt: &str) -> Option<Self> {
        let (integer, fraction) = fmt.trim().strip_prefix(['Q', 'q'])?.split_once('.')?;
        if !integer
            .bytes()
            .chain(fraction.bytes())
            .all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let word = Self {
            integer_bits: f64::from(integer.parse::<u8>().ok()?),
            fraction_bits: f64::from(fraction.parse::<u8>().ok()?),
        };
        validate_quantizer(&word).then_some(word)
    }
}

/// Require integral widths, a sign bit and a word that fits the signed carrier.
pub fn validate_quantizer(state: &QFormat) -> bool {
    state.integer_bits >= 1.0
        && state.fraction_bits >= 0.0
        && state.integer_bits.fract() == 0.0
        && state.fraction_bits.fract() == 0.0
        && state.total_bits() <= 64.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_all_signed_widths() {
        assert_eq!(QFormat::from_string(" q8.8 "), Some(QFormat::default()));
        for width in 1..=64 {
            for integer in 1..=width {
                let word =
                    QFormat::from_string(&format!("Q{integer}.{}", width - integer)).unwrap();
                let limit = 1_i128 << (width - 1);
                assert_eq!((word.min_val() * word.scale()) as i128, -limit);
                let code = (word.max_val() * word.scale()) as i128;
                assert!(code < limit);
                assert!(code == limit - 1 || word.max_val().next_up() == -word.min_val());
            }
        }
    }

    #[test]
    fn malformed_widths_have_no_usable_limits() {
        for label in ["Q0.8", "Q1.64", "Q+1.5", "Q1.", "UQ1.2", "Q2.3.4"] {
            assert!(QFormat::from_string(label).is_none());
        }
        for bits in [f64::NAN, f64::INFINITY, -1.0, 1.5] {
            let q = QFormat {
                fraction_bits: bits,
                ..QFormat::default()
            };
            assert!(!validate_quantizer(&q));
            assert!(q.max_val().is_nan());
            assert!(q.min_val().is_nan());
        }
    }
}
