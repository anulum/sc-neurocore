# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike train compression codec

"""Neural data compression: spike-raster codecs and a raw-waveform codec with lossy and lossless modes."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "SpikeCodec": "codec",
    "CompressionResult": "codec",
    "DeltaSpikeCodec": "delta_codec",
    "DeltaCompressionResult": "delta_codec",
    "StreamingSpikeCodec": "streaming_codec",
    "StreamingCompressionResult": "streaming_codec",
    "AERSpikeCodec": "aer_codec",
    "AERCompressionResult": "aer_codec",
    "WaveformCodec": "waveform_codec",
    "WaveformCompressionResult": "waveform_codec",
    "WaveformDecodeResult": "waveform_codec",
    "LosslessStreamDecoder": "waveform_stream",
    "LosslessStreamEncoder": "waveform_stream",
    "SpikeEventDecoder": "spike_events",
    "SpikeEventEncoder": "spike_events",
    "SpikeEventWindow": "spike_events",
    "CodecWireFormat": "catalogue_types",
    "CodecVariant": "catalogue_types",
    "CodecDescriptor": "catalogue_types",
    "CodecAvailability": "catalogue_types",
    "probe_codec": "catalogue",
    "list_codec_descriptors": "catalogue",
    "describe_codec": "catalogue",
    "PredictiveSpikeCodec": "predictive_codec",
    "PredictiveCompressionResult": "predictive_codec",
    "get_codec": "registry",
    "list_codecs": "registry",
    "recommend_codec": "registry",
}
_MODULES = frozenset(_LAZY_EXPORTS.values())
_RESOLVED: set[str] = set()


def __dir__() -> list[str]:
    """List public symbols and their modules without importing codec implementations.

    Returns
    -------
    list[str]
        Sorted package attributes including exports awaiting their first use.
    """
    return sorted(set(globals()) | set(__all__) | _MODULES)


def __getattr__(name: str) -> Any:
    """Resolve a public export without loading unrelated optional backends.

    Parameters
    ----------
    name : str
        Public attribute requested from the codec package.

    Returns
    -------
    Any
        The original module, class or function, cached in the package namespace.

    Raises
    ------
    AttributeError
        If the requested name is not a public lazy export.
    """
    if name in _RESOLVED:
        # Another thread may have resolved this name after our cache miss.
        # A later deletion must stay visible to the availability probe.
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    if module_name := _LAZY_EXPORTS.get(name):
        module = import_module("." + module_name, __name__)
        value = getattr(module, name)
        value = globals().setdefault(name, value)
        _RESOLVED.add(name)
        return value
    if name in _MODULES:
        return import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CodecWireFormat",
    "CodecVariant",
    "CodecDescriptor",
    "CodecAvailability",
    "probe_codec",
    "list_codec_descriptors",
    "describe_codec",
    "SpikeCodec",
    "CompressionResult",
    "PredictiveSpikeCodec",
    "PredictiveCompressionResult",
    "DeltaSpikeCodec",
    "DeltaCompressionResult",
    "StreamingSpikeCodec",
    "StreamingCompressionResult",
    "AERSpikeCodec",
    "AERCompressionResult",
    "WaveformCodec",
    "WaveformCompressionResult",
    "WaveformDecodeResult",
    "LosslessStreamEncoder",
    "LosslessStreamDecoder",
    "SpikeEventEncoder",
    "SpikeEventDecoder",
    "SpikeEventWindow",
    "get_codec",
    "list_codecs",
    "recommend_codec",
]
