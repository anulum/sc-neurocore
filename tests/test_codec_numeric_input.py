# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Numeric recording boundaries

"""Check file bounds before mapping an NPY recording on Linux and Windows."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.cli.codec.recording import (
    RecordingOptions,
    encode_recording,
    open_recording_source,
)


@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
@pytest.mark.parametrize("vector", [False, True])
def test_numeric_extent(tmp_path: Path, version: tuple[int, int], vector: bool) -> None:
    """Preserve non-native byte order and storage order, then reject a missing byte."""
    path = tmp_path / "signal.npy"
    values = np.arange(12, dtype=">i2")
    samples = values if vector else np.asfortranarray(values.reshape(6, 2))
    with path.open("wb") as stream:
        np.lib.format.write_array(stream, samples, version=version, allow_pickle=False)
    options = RecordingOptions("lossless_stream")
    with open_recording_source(path, options) as source:
        actual = np.concatenate(list(source.windows([1, source.rows - 1])))
        np.testing.assert_array_equal(actual, values.reshape(source.rows, source.channels))
    packet = tmp_path / "recording"
    packet.write_bytes(b"previous")
    short = tmp_path / "short.npy"
    short.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="23 data bytes available, 24 declared"):
        encode_recording(short, packet, options, overwrite=True)
    assert packet.read_bytes() == b"previous"


@pytest.mark.parametrize(
    ("header", "reason"),
    [
        (b"\x04\x00", "version"),
        (b"\x01\x00\x00", "truncated"),
        (b"\x02\x00\xff\xff\xff\xff", "header size"),
        (b"\x03\x00\x02\x00\x00\x00\xff\n", "ASCII"),
    ],
)
def test_invalid_numeric_header(tmp_path: Path, header: bytes, reason: str) -> None:
    """Refuse invalid or oversized headers before mapping any sample bytes."""
    path = tmp_path / "input.npy"
    path.write_bytes(b"\x93NUMPY" + header)
    with ExitStack() as stack, pytest.raises(ValueError, match=reason):
        stack.enter_context(open_recording_source(path, RecordingOptions("isi")))


def test_empty_dimension(tmp_path: Path) -> None:
    """Reject an empty channel dimension before creating a packet."""
    path = tmp_path / "empty.npy"
    np.save(path, np.empty((3, 0), dtype=np.int8), allow_pickle=False)
    with pytest.raises(ValueError, match="positive integers"):
        encode_recording(path, tmp_path / "out", RecordingOptions("isi"))
