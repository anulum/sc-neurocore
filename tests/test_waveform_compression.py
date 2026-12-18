# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Waveform section writers and readers on real zlib and Zstandard frames

"""Exercise the section writer choice and both Zstandard readers on real frames."""

from __future__ import annotations

import importlib.util
import tracemalloc
import zlib
from collections.abc import Callable
from compression import zstd

import pytest
import zstandard

from sc_neurocore.spike_codec import _waveform_compression as compression

PAYLOAD = bytes(range(256)) * 40 + b"\x88" * 3000


@pytest.mark.parametrize(
    ("installed", "zlib_ng", "stdlib_zstd", "expected"),
    [
        (True, True, True, "zstandard"),
        (True, True, False, "zstandard"),
        (True, False, True, "zstandard"),
        (True, False, False, "zstandard"),
        (False, True, True, "stdlib"),
        (False, True, False, "zlib"),
        (False, False, True, "zlib"),
        (False, False, False, "zlib"),
    ],
)
def test_the_python_writer_follows_what_the_native_writer_can_repeat(
    installed: bool, zlib_ng: bool, stdlib_zstd: bool, expected: str
) -> None:
    """Classic zlib stays the writer unless zstandard is installed or zlib-ng would differ."""
    assert compression.choose_section_method(installed, zlib_ng, stdlib_zstd) == expected


@pytest.mark.parametrize(
    ("installed", "stdlib_zstd", "expected"),
    [
        (True, True, "zstandard"),
        (True, False, "zstandard"),
        (False, True, "stdlib"),
        (False, False, None),
    ],
)
def test_the_reader_prefers_the_package_the_writer_prefers(
    installed: bool, stdlib_zstd: bool, expected: str | None
) -> None:
    """The third-party reader comes first, then ``compression.zstd``, else none."""
    assert compression.choose_zstd_reader(installed, stdlib_zstd) == expected


def test_this_interpreter_is_measured_rather_than_assumed() -> None:
    """The measured choices follow this process's own packages and build."""
    installed = importlib.util.find_spec("zstandard") is not None
    built = importlib.util.find_spec("_zstd") is not None
    assert compression.stdlib_zstd_available() is built is True
    assert compression.section_method() == compression.choose_section_method(
        installed, hasattr(zlib, "ZLIBNG_VERSION"), built
    )
    assert compression.zstd_reader() == compression.choose_zstd_reader(installed, built)


def test_each_writer_produces_its_own_frame() -> None:
    """Each writer produces its library's bytes: zlib level 9, Zstandard level 19."""
    assert compression.compress_section(PAYLOAD, "zlib") == zlib.compress(PAYLOAD, 9)
    stdlib = compression.compress_section(PAYLOAD, "stdlib")
    assert stdlib == zstd.compress(PAYLOAD, level=19)
    package = compression.compress_section(PAYLOAD, "zstandard")
    assert package == zstandard.ZstdCompressor(level=19).compress(PAYLOAD)
    assert stdlib.startswith(compression.ZSTD_MAGIC) and package.startswith(compression.ZSTD_MAGIC)


@pytest.mark.parametrize("reader", ["zstandard", "stdlib"])
@pytest.mark.parametrize("writer", ["zstandard", "stdlib"])
def test_both_readers_read_both_writers(
    reader: compression.ZstdReader, writer: compression.SectionMethod
) -> None:
    """A frame from either writer decodes with or without its declared size."""
    frame = compression.compress_section(PAYLOAD, writer)
    assert compression.decode_zstd(frame, len(PAYLOAD), reader) == PAYLOAD
    assert compression.decode_zstd(frame, None, reader) == PAYLOAD


@pytest.mark.parametrize("reader", ["zstandard", "stdlib"])
def test_a_frame_declaring_another_size_is_refused(reader: compression.ZstdReader) -> None:
    """The frame header must declare exactly the section's uncompressed size."""
    frame = compression.compress_section(PAYLOAD, "stdlib")
    with pytest.raises(ValueError, match="zstd frame size differs from the section size"):
        compression.decode_zstd(frame, len(PAYLOAD) - 1, reader)


@pytest.mark.parametrize("damage", [lambda frame: frame[:-1], lambda frame: frame + b"\x00"])
def test_the_standard_library_reader_refuses_missing_and_trailing_bytes(
    damage: Callable[[bytes], bytes],
) -> None:
    """An unfinished frame or bytes after the frame end never pass as a section."""
    frame = damage(compression.compress_section(PAYLOAD, "stdlib"))
    with pytest.raises(ValueError, match="incomplete or trailing zstd bytes"):
        compression.decode_zstd(frame, len(PAYLOAD), "stdlib")


@pytest.mark.parametrize("reader", ["zstandard", "stdlib"])
def test_a_frame_without_a_declared_size_is_held_to_the_section_size(
    reader: compression.ZstdReader,
) -> None:
    """Without a size in its header, a frame still decodes only to the declared bytes."""
    frame = zstandard.ZstdCompressor(level=19, write_content_size=False).compress(PAYLOAD)
    assert zstandard.frame_content_size(frame) == -1
    assert zstd.get_frame_info(frame).decompressed_size is None
    assert compression.decode_zstd(frame, len(PAYLOAD), reader) == PAYLOAD
    with pytest.raises(ValueError, match="wrong uncompressed section size"):
        compression.decode_zstd(frame, len(PAYLOAD) + 1, reader)
    with pytest.raises((ValueError, zstandard.ZstdError)):
        compression.decode_zstd(frame, len(PAYLOAD) - 1, reader)


@pytest.mark.parametrize("reader", ["zstandard", "stdlib"])
def test_a_size_less_frame_cannot_expand_past_the_section(reader: compression.ZstdReader) -> None:
    """A frame that hides 64 MiB behind no declared size stops at the section bound."""
    frame = zstandard.ZstdCompressor(level=3, write_content_size=False).compress(bytes(64 << 20))
    tracemalloc.start()
    try:
        with pytest.raises((ValueError, zstandard.ZstdError)):
            compression.decode_zstd(frame, 4096, reader)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 << 20


def test_a_zstd_section_without_any_reader_is_refused() -> None:
    """An interpreter with neither reader names both ways to read the section."""
    with pytest.raises(ValueError, match="needs compression.zstd or zstandard"):
        compression.require_zstd_reader(None)
    assert compression.require_zstd_reader("stdlib") == "stdlib"


@pytest.mark.parametrize("method", ["zlib", "stdlib", "zstandard"])
def test_inflate_reads_every_writer(method: compression.SectionMethod) -> None:
    """The frame magic routes each section to its reader."""
    section = compression.compress_section(PAYLOAD, method)
    assert compression.inflate(section, len(PAYLOAD)) == PAYLOAD
    assert compression.inflate(section) == PAYLOAD


@pytest.mark.parametrize("damage", [lambda frame: frame[:-1], lambda frame: frame + b"\x00"])
@pytest.mark.parametrize("method", ["zlib", "stdlib"])
def test_inflate_refuses_damaged_sections(
    method: compression.SectionMethod, damage: Callable[[bytes], bytes]
) -> None:
    """Truncated and extended sections of either format are corrupted, not partial."""
    with pytest.raises(ValueError, match="corrupted"):
        compression.inflate(damage(compression.compress_section(PAYLOAD, method)), len(PAYLOAD))


def test_inflate_refuses_a_section_of_another_size() -> None:
    """A complete zlib stream that decodes to fewer bytes than declared is refused."""
    with pytest.raises(ValueError, match="corrupted: wrong uncompressed section size"):
        compression.inflate(zlib.compress(PAYLOAD, 9), len(PAYLOAD) + 5)
