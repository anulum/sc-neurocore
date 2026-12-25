# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Missing observations at codec entry points

"""Check admission before converting arrays or updating stream state."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.cli.codec.file import CodecFileHeader
from sc_neurocore.cli.codec.routes import make_file_encoder
from sc_neurocore.spike_codec import StreamingSpikeCodec, list_codec_descriptors, probe_codec
from sc_neurocore.spike_codec.waveform_stream import detect_adc_bits


@pytest.mark.parametrize(
    ("name", "variant", "raster", "backend"),
    [
        (codec.name, mode.name, codec.input_kind == "binary_raster", backend)
        for codec in list_codec_descriptors()
        for mode in codec.variants
        for backend in probe_codec(codec.name, mode.name).backend_choices
        if backend != "auto"
    ],
)
def test_missing_observation_preserves_encoder(
    name: str, variant: str, raster: bool, backend: str
) -> None:
    """Compare each encoder with a clean stream on both sides of a refused input."""
    header = CodecFileHeader(name, variant, 512, 2, 256, 20000, {})
    reference = make_file_encoder(header, backend)
    encoder = make_file_encoder(header, backend)
    signal = np.arange(512, dtype=np.int16).reshape(256, 2)
    data = (signal % 7 == 0).astype(np.int8) if raster else signal
    visible = np.ma.array(data, mask=False)
    assert encoder.encode(visible) == reference.encode(data)
    hidden = np.ma.array(data, mask=False)
    hidden[0, 0] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        encoder.encode(hidden)
    assert encoder.encode(data[::-1]) == reference.encode(data[::-1])


def test_streaming_rejects_masked_frames_and_chunks() -> None:
    """Validate each chunk before yielding any frames from that chunk."""
    codec = StreamingSpikeCodec(window_size=4, backend="python")
    samples = np.eye(8, dtype=np.int8)
    bad = np.ma.array(samples, mask=False)
    bad[-1, -1] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        codec.compress_frame(bad)
    stream = codec.iter_compress([samples[:4], bad])
    assert next(stream) == codec.compress_frame(samples[:4])
    with pytest.raises(ValueError, match="masked"):
        next(stream)


def test_adc_detection_rejects_missing_levels() -> None:
    """Do not infer an ADC width using an unobserved value."""
    samples = np.array([-32768, 0, 32767], dtype=np.int16)
    with pytest.raises(ValueError, match="masked"):
        detect_adc_bits(np.ma.array(samples, mask=[False, True, False]), backend="python")
    assert detect_adc_bits(np.ma.array(samples, mask=False)) == detect_adc_bits(samples)
