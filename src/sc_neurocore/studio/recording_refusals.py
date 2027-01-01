# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Words for a refused recording

"""Say in fixed words why the Studio refuses a recording."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

RECORDING_SEED_CHANGED = (
    "The stored recording is not the one that was admitted. Upload the recording again."
)
RECORDING_DECODED_LIMIT = (
    "The decoded recording would exceed the size limit of this Studio installation."
)
#: One sentence for every ``RecordingReason`` of :mod:`sc_neurocore.spike_codec.recording_refusals`.
RECORDING_REFUSED: Mapping[str, str] = MappingProxyType(
    {
        "codec_backend": "The chosen backend is not available for this codec in this installation.",
        "codec_file_checksum": (
            "The codec file is damaged or was changed: its checksum does not match its content."
        ),
        "codec_file_damaged": (
            "The codec file is damaged: one of its packets does not decode to the declared data."
        ),
        "codec_file_format": "The file is not a codec file of a version this installation reads.",
        "codec_file_metadata": "The codec file is damaged: its description cannot be read.",
        "codec_file_trailing": "The codec file is damaged: data follow its checksum.",
        "codec_file_truncated": "The codec file is incomplete: it ends before its checksum.",
        "codec_options": (
            "The codec does not accept the chosen options for the channels and the sample rate "
            "of this recording."
        ),
        "codec_samples": (
            "The codec does not accept the samples of this recording. Spike raster codecs need "
            "zeros and ones, lossless and spike event codecs whole 16-bit numbers, and the "
            "others finite numbers."
        ),
        "codec_unknown": "This installation has no codec or variant of that name.",
        "decoded_limit": RECORDING_DECODED_LIMIT,
        "event_csv_header": "The first line of the event CSV must be sample,channel.",
        "event_csv_line": (
            "Every further line of the event CSV must hold one whole sample index, a comma and "
            "one whole channel index."
        ),
        "event_csv_order": (
            "The events of the CSV must be sorted, unique and inside the given rows and channels."
        ),
        "geometry_limits": (
            "The rows, channels, frame rows or sample rate of the recording are outside the "
            "limits of a codec file."
        ),
        "geometry_unused": (
            "Rows and channels may be given only for event CSV and legacy RLE recordings."
        ),
        "legacy_rle_geometry": (
            "The given rows and channels do not match the length of the legacy RLE recording."
        ),
        "legacy_rle_runs": "The legacy RLE recording is damaged: its runs do not fill its raster.",
        "npy_shape": "An NPY recording must hold numbers in one or two dimensions.",
        "npy_trailing": "The NPY file holds more than one array, or other data after its array.",
        "npy_unreadable": "The file is damaged or is not a NumPy array.",
        "output_limit": (
            "The encoded recording would exceed the size limit of this Studio installation."
        ),
        "raster_codec_only": (
            "Event CSV and legacy RLE recordings need a codec for spike rasters."
        ),
        "sample_rate_required": "The spike event codec needs the sample rate of the recording.",
        "wav_float": "This WAV uses floating-point samples. Export it as uncompressed signed 16-bit PCM.",
        "wav_format": "A WAV recording must hold uncompressed signed 16-bit samples.",
        "wav_sample_rate": "The given sample rate differs from the one in the WAV file.",
        "wav_unreadable": "The WAV file is damaged or incomplete.",
    }
)
"""Public sentence of every reason a recording reader or a codec can give."""
