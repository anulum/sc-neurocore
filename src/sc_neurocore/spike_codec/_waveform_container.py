# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Python bridge to the complete native waveform codec

"""Locate the complete native API and pass its options across the extension boundary."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Protocol, cast

import numpy as np

NATIVE_CONTAINER_SYMBOLS = ("waveform_container_encode", "waveform_container_decode")


@dataclass(frozen=True, slots=True)
class NativeWaveformOptions:
    """Validated options passed as attributes to the complete native encoder."""

    mode: str
    threshold_sigma: float
    snippet_samples: int
    max_templates: int
    template_threshold: float
    quantize_bits: int
    adc_bits: int | None
    zstandard: bool
    denoise_background: bool


class NativeWaveformCodec(Protocol):
    """Whole-container functions exposed by the installed Rust extension."""

    WAVEFORM_CONTAINER_ZSTD: bool

    def waveform_container_encode(
        self, samples: np.ndarray[Any, Any], options: NativeWaveformOptions
    ) -> tuple[bytes, int, int, int, int, int]:
        """Encode and return the packet, event counts and section lengths."""
        ...

    def waveform_container_decode(
        self, packet: bytes, max_samples: int
    ) -> tuple[str, np.ndarray[Any, Any] | None, np.ndarray[Any, Any] | None]:
        """Return the mode, detected raster and reconstructed samples."""
        ...


def supports_channel_feedback(engine: ModuleType) -> bool:
    """Check the writer capability independently of the engine version string."""
    return getattr(engine, "_waveform_channel_feedback", False) is True


def waveform_scope(engine: ModuleType | None, container: NativeWaveformCodec | None) -> str:
    """Identify the native work selected for one encoding or decoding operation."""
    if container is not None:
        return "container"
    return "signal_kernels" if engine is not None else "none"


def native_container(
    engine: ModuleType | None, backend: str, *, full_encoder: bool = False
) -> NativeWaveformCodec | None:
    """Resolve native operations without requiring new writer features from readers."""
    if engine is not None and all(
        callable(getattr(engine, symbol, None)) for symbol in NATIVE_CONTAINER_SYMBOLS
    ):
        if full_encoder and not supports_channel_feedback(engine):
            if backend == "rust":
                raise ValueError(
                    "backend 'rust' needs sc_neurocore_engine with channel feedback for full mode"
                )
            return None
        return cast(NativeWaveformCodec, engine)
    if backend == "rust":
        raise ValueError("backend 'rust' needs sc_neurocore_engine with the complete WaveformCodec")
    return None


def has_optional_module(name: str) -> bool:
    """Check an optional dependency and propagate errors from a present installation."""
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        return False
    return True
