# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Missing observations in recording windows

"""Keep missing samples out of raster and waveform recordings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.cli.codec.file import CodecFileHeader
from sc_neurocore.cli.codec.recording import decode_recording, encode_recording_windows


@pytest.mark.parametrize("codec", ["streaming", "isi", "lossless_stream", "waveform"])
@pytest.mark.parametrize("missing", [0, 8])
def test_masked_window_aborts_recording(tmp_path: Path, codec: str, missing: int) -> None:
    """Reject a hidden value in the first or final window before publishing progress."""
    target = tmp_path / "recording.sc-codec"
    header = CodecFileHeader(codec, "lossless", 9, 2, 6, 20000, {})
    dtype = np.int8 if codec in ("streaming", "isi") else np.int16
    samples = (np.arange(18).reshape(9, 2) % 2).astype(dtype)
    target.write_bytes(b"existing recording")
    observed: list[int] = []
    masked = np.ma.array(samples, mask=False)
    masked[missing, 1] = np.ma.masked
    with pytest.raises(ValueError, match="masked samples"):
        encode_recording_windows(
            target,
            header,
            [masked[:6], masked[6:]],
            backend="python",
            overwrite=True,
            progress=lambda done, total: observed.append(done),
        )
    assert observed == ([] if missing == 0 else [6])
    assert target.read_bytes() == b"existing recording"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("mask", [False, np.ma.nomask])
def test_clear_mask_keeps_every_observation(tmp_path: Path, mask: bool | np.bool_) -> None:
    """A clear mask retains observed zeros, signed extremes and channel order."""
    target = tmp_path / "recording.sc-codec"
    output = tmp_path / "decoded.npy"
    samples = np.array([[0, 32767], [-32768, 0], [-1, 1]], dtype=np.int16)
    header = CodecFileHeader("lossless_stream", "lossless", 3, 2, 2, 20000, {})
    data = np.ma.array(samples, mask=mask)
    encode_recording_windows(target, header, [data[:2], data[2:]], backend="python")
    decode_recording(target, output, backend="python")
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), samples, strict=True)
