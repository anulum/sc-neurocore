// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Complete decimal timesteps for the balanced network

//! Decimal clock shared in semantics with the Studio Python scheduler.

const MAX_STEPS: u128 = 50_000;

/// Count complete steps from the shortest round-trip decimal inputs.
pub(super) fn complete_steps(duration: f64, dt: f64) -> usize {
    if !duration.is_finite() || duration <= 0.0 || !dt.is_finite() || dt <= 0.0 {
        return 0;
    }
    let (duration, duration_exponent) = decimal_parts(duration);
    let (dt, step_exponent) = decimal_parts(dt);
    let shift = duration_exponent - step_exponent;
    // A binary64 shortest decimal has at most 17 significant digits.
    // These bounds keep every product within u128 and preserve the cap.
    let steps = match shift {
        ..=-17 => 0,
        -16..=-1 => duration / (dt * 10_u128.pow(shift.unsigned_abs())),
        0..=21 => duration * 10_u128.pow(shift.unsigned_abs()) / dt,
        22.. => MAX_STEPS,
    };
    steps.min(MAX_STEPS) as usize
}

/// Decompose a positive finite binary64 into a decimal coefficient and exponent.
fn decimal_parts(value: f64) -> (u128, i32) {
    let shortest = format!("{value:e}");
    let (mantissa, _) = shortest
        .split_once('e')
        .expect("scientific format includes an exponent");
    let precision = mantissa.split_once('.').map_or(0, |(_, tail)| tail.len());
    // Rust's shortest formatter can choose the upper decimal at a midpoint.
    // Explicit precision rounds ties to even, matching Python's float repr.
    let rounded = format!("{value:.precision$e}");
    let (mantissa, exponent) = rounded
        .split_once('e')
        .expect("scientific format includes an exponent");
    let exponent: i32 = exponent.parse().expect("binary64 exponent fits i32");
    let coefficient = mantissa
        .bytes()
        .filter(u8::is_ascii_digit)
        .fold(0_u128, |digits, digit| {
            digits * 10 + u128::from(digit - b'0')
        });
    (coefficient, exponent - precision as i32)
}
