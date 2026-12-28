// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — WFC2 continuous background section

use super::compression;
use super::wavelet;
use super::wire::{Header, Reader};
use super::{kernels, zeroed, WaveformConfig};

pub(super) fn encode(
    waveform: &[f32],
    time_rows: usize,
    channels: usize,
    spike_times: &[Vec<usize>],
    config: &WaveformConfig,
) -> Result<Vec<u8>, String> {
    let (rows, mut background) = kernels::extract_background(
        waveform,
        time_rows,
        channels,
        spike_times,
        config.snippet_samples / 2,
    );
    // Threshold each electrode separately. Removing small details from
    // neighbouring differences would add those losses along an entire row.
    if config.denoise_background {
        wavelet::denoise(&mut background, rows, channels);
    }
    for row in background.chunks_exact_mut(channels) {
        for c in (1..channels).rev() {
            row[c] -= row[c - 1];
        }
    }
    if background.iter().any(|value| !value.is_finite()) {
        return Err("non-finite WaveformCodec background".into());
    }
    let dmax = background
        .iter()
        .skip(channels)
        .zip(&background)
        .map(|(current, previous)| (current - previous).abs())
        .fold(1e-6_f32, f32::max);
    if !dmax.is_finite() {
        return Err("non-finite WaveformCodec delta scale".into());
    }
    let half = 1_i32 << (config.quantize_bits - 1);
    let step = step(dmax, half);
    let payload = if channels == 1 {
        let codes = kernels::quantize_background(&background, rows, channels, step, half);
        let last = codes[1..].iter().fold(background[0], |sample, &code| {
            sample + f32::from(code) * step
        });
        check_reconstruction(last)?;
        codes.into_iter().map(|code| code as u8).collect()
    } else {
        channel_codes(&background, channels, step, half)?
    };
    let mut bytes = (rows as u32).to_be_bytes().to_vec();
    bytes.extend_from_slice(&(channels as u32).to_be_bytes());
    bytes.extend_from_slice(&dmax.to_be_bytes());
    for &sample in &background[..channels] {
        bytes.extend_from_slice(&sample.to_be_bytes());
    }
    bytes.extend_from_slice(&compression::compress(&payload, config.compression)?);
    Ok(bytes)
}

/// Once a decoder sum overflows, later additions cannot make it finite.
fn check_reconstruction(last: f32) -> Result<(), String> {
    if !last.is_finite() {
        return Err("non-finite WaveformCodec reconstructed background".into());
    }
    Ok(())
}

/// Round the required correction at each electrode, then transmit the
/// difference from the correction already sent for its left neighbour.
///
/// The decoder integrates each column through time in float32. The prefix
/// of the remaining errors is the change needed at the current electrode.
/// Accumulate that prefix in float64 before rounding to avoid losing small
/// residuals. A saturated code consumes only the steps it actually sends.
fn channel_codes(
    background: &[f32],
    channels: usize,
    step: f32,
    half: i32,
) -> Result<Vec<u8>, String> {
    let mut codes = zeroed(background.len(), 0_u8)?;
    let mut restored = background[..channels].to_vec();
    check_reconstruction(restored.iter().sum())?;
    let rows = background.chunks_exact(channels).skip(1);
    let output = codes.chunks_exact_mut(channels).skip(1);
    for (target, row) in rows.zip(output) {
        let mut error = 0.0_f64;
        let mut sent = 0.0_f64;
        let mut electrode = 0.0_f32;
        for ((&sample, previous), byte) in target.iter().zip(&mut restored).zip(row) {
            error += f64::from(sample) - f64::from(*previous);
            let needed = (error / f64::from(step)).round_ties_even();
            let code = (needed - sent).clamp(f64::from(-half), f64::from(half - 1));
            sent += code;
            *byte = code as i8 as u8;
            *previous += (code as f32) * step;
            electrode += *previous;
        }
        check_reconstruction(electrode)?;
    }
    Ok(codes)
}

pub(super) fn decode(bytes: &[u8], header: Header) -> Result<Vec<f32>, String> {
    if bytes.len() < 12 {
        return Err("full-mode stream lacks its background section".into());
    }
    let mut reader = Reader::new(bytes);
    let rows = reader.u32()? as usize;
    let channels = reader.u32()? as usize;
    let dmax = reader.f32()?;
    let ds = kernels::BACKGROUND_DOWNSAMPLE;
    let expected_rows = if header.rows < ds {
        header.rows
    } else {
        header.rows / ds
    };
    if rows != expected_rows || channels != header.channels {
        return Err("WaveformCodec background dimensions disagree with the header".into());
    }
    let half = 1_i32 << (header.quantize_bits - 1);
    let step = step(dmax, half);
    if step <= 0.0 {
        return Err("invalid WaveformCodec background delta scale".into());
    }
    let first: Vec<_> = (0..channels)
        .map(|_| reader.f32())
        .collect::<Result<_, _>>()?;
    let data = compression::decompress(reader.rest(), rows * channels)?;
    let codes: Vec<_> = data.into_iter().map(|code| code as i8).collect();
    if codes[..channels].iter().any(|&code| code != 0)
        || codes
            .iter()
            .any(|&code| !(-half..half).contains(&i32::from(code)))
    {
        return Err("invalid WaveformCodec background code".into());
    }
    let mut restored = kernels::reconstruct_background(&codes, rows, channels, &first, step);
    for row in restored.chunks_exact_mut(channels) {
        for c in 1..channels {
            row[c] += row[c - 1];
        }
    }
    if restored.iter().any(|value| !value.is_finite()) {
        return Err("non-finite WaveformCodec reconstructed background".into());
    }
    if rows == header.rows {
        return Ok(restored);
    }
    let mut waveform = zeroed(header.rows * channels, 0.0)?;
    for (index, row) in waveform.chunks_exact_mut(channels).enumerate() {
        let source = (index / ds).min(rows - 1);
        row.copy_from_slice(&restored[source * channels..(source + 1) * channels]);
    }
    Ok(waveform)
}

fn step(dmax: f32, half: i32) -> f32 {
    dmax / (half - 1).max(1) as f32
}
