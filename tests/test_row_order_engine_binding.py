# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Row order of the matrices that the engine reads
"""Refuse a matrix whose rows do not lie one after the other.

An array in Fortran order is contiguous as well, but its memory runs down the
columns. A binding that divides that memory by the shape reads another matrix.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sc_neurocore.spike_codec._waveform_container import NativeWaveformOptions
from tests.engine_requirement import require_engine

_ENGINE = require_engine()

_RNG = np.random.default_rng(20261228)
_RASTER = (_RNG.random((40, 6)) < 0.2).astype(np.int8)
_WINDOW = _RNG.normal(0.0, 200.0, (640, 4)).astype(np.int16)
_WAVEFORM = _WINDOW.astype(np.float32)
_CODES = _RNG.integers(-3, 4, (32, 4)).astype(np.int8)
_FEATURES = _RNG.random((6, 4))
_PACKED = _RNG.integers(0, 2**63, (4, 4), dtype=np.uint64)
_THRESHOLDS = np.full(4, -300.0, dtype=np.float32)
_LOSSLESS = NativeWaveformOptions(
    mode="lossless",
    threshold_sigma=4.5,
    snippet_samples=48,
    max_templates=16,
    template_threshold=0.9,
    quantize_bits=6,
    adc_bits=16,
    zstandard=False,
    denoise_background=False,
)


def _spike_events(window: np.ndarray[Any, Any]) -> object:
    """Encode one window of a one-kilohertz recording into spike events."""
    encoder = _ENGINE.SpikeEventEncoder(4, 1000.0, 10, 10, 4.5, 100.0, 300.0, 20, False, 4, 0, 1)
    return encoder.encode(window)


def _update_world_model(weights: np.ndarray[Any, Any]) -> None:
    """Take one learning step in the memory of ``weights``."""
    _ENGINE.py_update_spike_world_model(
        weights,
        np.zeros(6),
        np.ones(4),
        np.full(6, 0.5),
        np.ones(6),
        0.1,
    )


_READERS: dict[str, tuple[np.ndarray[Any, Any], Callable[[np.ndarray[Any, Any]], object]]] = {
    "delta raster": (_RASTER, lambda m: _ENGINE.delta_encode_raster(m, 4, 8, "auto")),
    "isi raster": (_RASTER, lambda m: _ENGINE.isi_encode_raster(m, 8, "auto")),
    "address events": (_RASTER, lambda m: _ENGINE.address_event_encode_raster(m, 16, 8)),
    "raster frame": (_RASTER, lambda m: _ENGINE.raster_stream_encode_frame(m)),
    "raster stream": (_RASTER, lambda m: _ENGINE.raster_stream_encode_raster(m, 10)),
    "noise thresholds": (_WAVEFORM, lambda m: _ENGINE.waveform_codec_noise_thresholds(m, 4.5)),
    "detected spikes": (
        _WAVEFORM,
        lambda m: _ENGINE.waveform_codec_detect_spikes(m, _THRESHOLDS, 8),
    ),
    "background": (
        _WAVEFORM,
        lambda m: _ENGINE.waveform_codec_extract_background(m, [[], [], [], []], 4),
    ),
    "matched templates": (
        _WAVEFORM[:32],
        lambda m: _ENGINE.waveform_codec_template_match(m, 4, 0.9),
    ),
    "quantised background": (
        _WAVEFORM,
        lambda m: _ENGINE.waveform_codec_quantize_background(m, 8.0, 31),
    ),
    "rebuilt background": (
        _CODES,
        lambda m: _ENGINE.waveform_codec_reconstruct_background(m, _THRESHOLDS, 8.0),
    ),
    "waveform container": (
        _WINDOW,
        lambda m: _ENGINE.waveform_container_encode(m, _LOSSLESS),
    ),
    "spike events": (_WINDOW, _spike_events),
    "lossless window": (
        _WINDOW,
        lambda m: _ENGINE.WaveformLosslessEncoder(4, 16, 1).encode(m),
    ),
    "dense batch": (
        _FEATURES,
        lambda m: _ENGINE.DenseLayer(4, 3, 256).forward_batch_numpy(m, 7),
    ),
    "packed dense input": (
        _PACKED,
        lambda m: _ENGINE.DenseLayer(4, 3, 256).forward_prepacked_numpy(m),
    ),
    "world-model weights": (_RNG.random((6, 4)), _update_world_model),
}


@pytest.mark.parametrize("name", sorted(_READERS))
def test_a_matrix_in_another_order_is_refused(name: str) -> None:
    """Read rows that lie one after the other and refuse columns or strides.

    Parameters
    ----------
    name
        The binding that takes the matrix.
    """
    matrix, read = _READERS[name]
    read(matrix.copy(order="C"))
    by_columns = np.asfortranarray(matrix)
    with pytest.raises(ValueError, match="C-contiguous"):
        read(by_columns)
    with_gaps = np.repeat(matrix, 2, axis=1)[:, ::2]
    with pytest.raises((TypeError, ValueError), match="contiguous"):
        read(with_gaps)
    np.testing.assert_array_equal(by_columns, matrix)
    np.testing.assert_array_equal(with_gaps, matrix)
