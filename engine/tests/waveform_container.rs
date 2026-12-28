// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Public native waveform container contracts

//! Exercise complete packets through the standalone Rust API.

use sc_neurocore_engine::codecs::waveform_container::{
    decode, encode_lossless, encode_lossy, WaveformConfig, WaveformMode, WaveformSamples,
};

fn trace(rows: usize, channels: usize) -> Vec<i16> {
    (0..rows)
        .flat_map(|t| (0..channels).map(move |c| (t, c)))
        .map(|(t, c)| match t {
            1 | 136 | 258 => -12000 + 100 * c as i16,
            _ => 40 * c as i16 + (t % 29) as i16 - 17,
        })
        .collect()
}

/// An eighth of a step per neighbour must be visible at distant electrodes.
#[test]
fn full_mode_tracks_the_electrodes_across_a_wide_ramp() {
    let (rows, channels) = (32, 1024);
    let mut samples = vec![0.0_f32; rows * channels];
    for row in samples[16 * channels..].chunks_exact_mut(channels) {
        for (index, value) in row.iter_mut().enumerate() {
            *value = 7.0 + index as f32 / 8.0;
        }
    }
    let config = WaveformConfig {
        quantize_bits: 4,
        ..WaveformConfig::default()
    };
    let encoded = encode_lossy(&samples, rows, channels, &config).unwrap();
    assert_eq!(encoded.spikes, 0);
    let decoded = decode(&encoded.packet, samples.len()).unwrap();
    let Some(WaveformSamples::Approximate(values)) = decoded.samples else {
        panic!("missing full-mode samples");
    };
    for (value, sample) in values.iter().zip(samples) {
        assert_eq!(*value, sample.round_ties_even());
    }
    assert_eq!(values.last(), Some(&135.0));
}

/// A clipped correction leaves a residual for the next electrode in the row.
#[test]
fn full_mode_accounts_for_the_steps_actually_sent() {
    for (bits, target, expected) in [
        (2, [0.5, 1.5, 1.5, 1.0], [0.0, 1.0, 2.0, 1.0]),
        (1, [1.0, 0.0, -1.0, -2.0], [0.0, 0.0, -1.0, -2.0]),
    ] {
        let config = WaveformConfig {
            quantize_bits: bits,
            ..WaveformConfig::default()
        };
        let samples = [[0.0; 4], target].concat();
        let encoded = encode_lossy(&samples, 2, 4, &config).unwrap();
        assert_eq!(encoded.spikes, 0);
        let decoded = decode(&encoded.packet, samples.len()).unwrap();
        let Some(WaveformSamples::Approximate(values)) = decoded.samples else {
            panic!("missing full-mode samples");
        };
        assert_eq!(&values[..4], &[0.0; 4]);
        assert_eq!(&values[4..], &expected);
    }
}

/// Test the first stored value as well as the rows that have temporal codes.
#[test]
fn full_mode_rejects_overflow_in_averages_and_wavelet_coefficients() {
    let mut block = [0.0_f32; 16];
    block[..5].fill(f32::MAX / 4.0);
    let config = WaveformConfig::default();
    let error = encode_lossy(&block, block.len(), 1, &config).unwrap_err();
    assert!(error.contains("non-finite WaveformCodec background"));

    let rows = 131_072;
    let mut plateau = vec![0.0; rows];
    plateau[..rows / 3].fill(f32::MAX * 0.055);
    let unfiltered = encode_lossy(&plateau, rows, 1, &config).unwrap();
    let decoded = decode(&unfiltered.packet, rows).unwrap();
    let Some(WaveformSamples::Approximate(samples)) = decoded.samples else {
        panic!("missing full-mode samples");
    };
    assert_eq!(samples.len(), rows);
    assert!(samples.iter().all(|sample| sample.is_finite()));
    let denoised = WaveformConfig {
        denoise_background: true,
        ..config
    };
    let error = encode_lossy(&plateau, rows, 1, &denoised).unwrap_err();
    assert!(error.contains("non-finite WaveformCodec background"));
}

/// A signed code must also fit when the decoder accumulates it in float32.
#[test]
fn full_mode_rejects_unrepresentable_decoded_sums() {
    let config = WaveformConfig {
        quantize_bits: 2,
        ..WaveformConfig::default()
    };
    for (channels, values) in [
        (2, vec![0.0, 0.0, 2.0e38, 3.1e38, 0.0, 0.0]),
        (1, vec![1.1e38, 3.3e38, 0.0, 0.0, 0.0]),
    ] {
        let rows = values.len() / channels;
        let error = encode_lossy(&values, rows, channels, &config).unwrap_err();
        assert!(error.contains("non-finite WaveformCodec reconstructed background"));
    }
}

#[test]
fn every_mode_encodes_and_decodes_its_declared_geometry() {
    let (rows, channels) = (259, 3);
    let samples = trace(rows, channels);
    let values: Vec<_> = samples.iter().copied().map(f32::from).collect();
    for mode in [
        WaveformMode::Spike,
        WaveformMode::Waveform,
        WaveformMode::Full,
        WaveformMode::Lossless,
        WaveformMode::LosslessRice,
    ] {
        let config = WaveformConfig {
            mode,
            snippet_samples: 13,
            denoise_background: true,
            ..WaveformConfig::default()
        };
        let encoded = if mode.is_lossless() {
            encode_lossless(&samples, rows, channels, &config).unwrap()
        } else {
            encode_lossy(&values, rows, channels, &config).unwrap()
        };
        assert!(encoded.packet.starts_with(b"WFC2"));
        let restored = decode(&encoded.packet, rows * channels).unwrap();
        assert_eq!(
            (restored.mode, restored.rows, restored.channels),
            (mode, rows, channels)
        );
        if mode.is_lossless() {
            assert!(restored.raster.is_none());
            assert!(
                matches!(restored.samples, Some(WaveformSamples::Exact(values)) if values == samples)
            );
            assert_eq!(encoded.spikes, 0);
        } else {
            let raster = restored.raster.unwrap();
            assert_eq!(encoded.spikes, 9);
            assert_eq!(
                raster.iter().filter(|&&active| active != 0).count(),
                encoded.spikes
            );
            for time in [1, 136, 258] {
                assert_eq!(&raster[time * channels..(time + 1) * channels], &[1; 3]);
            }
            if mode == WaveformMode::Spike {
                assert!(restored.samples.is_none());
                assert_eq!(encoded.snippet_bytes + encoded.background_bytes, 0);
            } else {
                assert!(
                    matches!(restored.samples, Some(WaveformSamples::Approximate(values)) if values.len() == rows * channels)
                );
                assert!(encoded.snippet_bytes > 0);
                assert_eq!(encoded.background_bytes > 0, mode == WaveformMode::Full);
            }
        }
    }
}

#[test]
fn original_waveform_packets_keep_checksum_sample_cap_and_legacy_spikes() {
    let rows = 259;
    let values: Vec<_> = trace(rows, 1).into_iter().map(f32::from).collect();
    let config = WaveformConfig {
        mode: WaveformMode::Spike,
        ..WaveformConfig::default()
    };
    let packet = encode_lossy(&values, rows, 1, &config).unwrap().packet;
    assert!(decode(&packet, rows - 1)
        .unwrap_err()
        .contains("max_samples"));
    let mut invalid = packet.clone();
    invalid[20] ^= 1;
    assert!(decode(&invalid, rows).unwrap_err().contains("checksum"));
    let mut old = packet[..packet.len() - 4].to_vec();
    old[..4].copy_from_slice(b"WFCX");
    assert_eq!(
        decode(&old, rows).unwrap().raster,
        decode(&packet, rows).unwrap().raster
    );
    old[19] = WaveformMode::Full as u8;
    assert!(decode(&old, rows).unwrap_err().contains("legacy WFCX"));
}

#[cfg(feature = "waveform-zstd")]
#[test]
fn native_zstd_frames_match_zlib_reconstruction() {
    use sc_neurocore_engine::codecs::waveform_container::SectionCompression;
    let rows = 513;
    let values: Vec<_> = trace(rows, 2).into_iter().map(f32::from).collect();
    let mut config = WaveformConfig {
        denoise_background: true,
        ..WaveformConfig::default()
    };
    let zlib = encode_lossy(&values, rows, 2, &config).unwrap();
    config.compression = SectionCompression::Zstandard;
    let zstd = encode_lossy(&values, rows, 2, &config).unwrap();
    for (packet, magic) in [
        (&zstd.packet, [0x28, 0xb5, 0x2f, 0xfd]),
        (&zlib.packet, [0x78, 0xda, 0, 0]),
    ] {
        assert!(packet.windows(2).any(|window| window == &magic[..2]));
    }
    let left = decode(&zlib.packet, rows * 2).unwrap();
    let right = decode(&zstd.packet, rows * 2).unwrap();
    assert_eq!(left.raster, right.raster);
    match (left.samples, right.samples) {
        (Some(WaveformSamples::Approximate(a)), Some(WaveformSamples::Approximate(b))) => {
            assert_eq!(a, b)
        }
        _ => panic!("full packets must both reconstruct the waveform"),
    }
}
