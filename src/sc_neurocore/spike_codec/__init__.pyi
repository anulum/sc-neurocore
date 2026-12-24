# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public types for lazy codec exports

"""Expose codec signatures without importing their implementations at runtime."""

from .aer_codec import AERSpikeCodec as AERSpikeCodec, AERCompressionResult as AERCompressionResult
from .catalogue import (
    describe_codec as describe_codec,
    list_codec_descriptors as list_codec_descriptors,
    probe_codec as probe_codec,
)
from .catalogue_types import (
    CodecAvailability as CodecAvailability,
    CodecDescriptor as CodecDescriptor,
    CodecVariant as CodecVariant,
    CodecWireFormat as CodecWireFormat,
)
from .codec import SpikeCodec as SpikeCodec, CompressionResult as CompressionResult
from .delta_codec import (
    DeltaSpikeCodec as DeltaSpikeCodec,
    DeltaCompressionResult as DeltaCompressionResult,
)
from .predictive_codec import (
    PredictiveCompressionResult as PredictiveCompressionResult,
    PredictiveSpikeCodec as PredictiveSpikeCodec,
)
from .registry import (
    get_codec as get_codec,
    list_codecs as list_codecs,
    recommend_codec as recommend_codec,
)
from .spike_events import (
    SpikeEventDecoder as SpikeEventDecoder,
    SpikeEventEncoder as SpikeEventEncoder,
    SpikeEventWindow as SpikeEventWindow,
)
from .streaming_codec import (
    StreamingSpikeCodec as StreamingSpikeCodec,
    StreamingCompressionResult as StreamingCompressionResult,
)
from .waveform_codec import (
    WaveformCodec as WaveformCodec,
    WaveformCompressionResult as WaveformCompressionResult,
    WaveformDecodeResult as WaveformDecodeResult,
)
from .waveform_stream import (
    LosslessStreamDecoder as LosslessStreamDecoder,
    LosslessStreamEncoder as LosslessStreamEncoder,
)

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
