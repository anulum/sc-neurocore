# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Section compression shared by the Python and native waveform writers

"""Choose the waveform section compressor and read bounded zlib and Zstandard frames.

The native writer uses classic zlib at level 9 or Zstandard at level 19. CPython
builds that link zlib-ng, such as CPython 3.14 on Windows, write different DEFLATE
bytes at the same level, so on those builds Python writes Zstandard through the
standard library's ``compression.zstd`` and asks the native writer for the same.

:class:`~sc_neurocore.spike_codec.WaveformCodec` uses this module for every
compressed WFC2 section. Call :func:`section_method` to see which writer this
interpreter uses, and :func:`inflate` to read a compressed section within its
declared size.
"""

from __future__ import annotations

import importlib.util
import zlib
from typing import Literal

from ._waveform_container import has_optional_module

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

SectionMethod = Literal["zstandard", "stdlib", "zlib"]
ZstdReader = Literal["zstandard", "stdlib"]


def choose_section_method(zstandard: bool, zlib_ng: bool, stdlib_zstd: bool) -> SectionMethod:
    """Pick the writer whose bytes the native classic-zlib or Zstandard writer repeats.

    Parameters
    ----------
    zstandard : bool
        Whether the third-party ``zstandard`` package imports.
    zlib_ng : bool
        Whether this interpreter's ``zlib`` module is zlib-ng.
    stdlib_zstd : bool
        Whether this interpreter has the ``_zstd`` extension behind ``compression.zstd``.

    Returns
    -------
    {"zstandard", "stdlib", "zlib"}
        ``zstandard`` when the package is installed, ``stdlib`` on a zlib-ng build with
        ``compression.zstd``, and classic ``zlib`` otherwise.
    """
    if zstandard:
        return "zstandard"
    if zlib_ng and stdlib_zstd:
        return "stdlib"
    return "zlib"


def stdlib_zstd_available() -> bool:
    """Report whether this interpreter was built with the ``_zstd`` extension.

    Returns
    -------
    bool
        True when ``compression.zstd`` can load its compression library.
    """
    return importlib.util.find_spec("_zstd") is not None


def section_method() -> SectionMethod:
    """Measure this interpreter and its installed packages, then choose the writer.

    Returns
    -------
    {"zstandard", "stdlib", "zlib"}
        The method :func:`choose_section_method` selects for this process.
    """
    return choose_section_method(
        has_optional_module("zstandard"),
        hasattr(zlib, "ZLIBNG_VERSION"),
        stdlib_zstd_available(),
    )


def compress_section(data: bytes, method: SectionMethod) -> bytes:
    """Compress one residual or background section with the chosen writer.

    Parameters
    ----------
    data : bytes
        Uncompressed section bytes.
    method : {"zstandard", "stdlib", "zlib"}
        Writer chosen by :func:`section_method`.

    Returns
    -------
    bytes
        A Zstandard level-19 frame, or a zlib level-9 stream for ``zlib``.
    """
    if method == "zstandard":
        import zstandard

        return bytes(zstandard.ZstdCompressor(level=19).compress(data))
    if method == "stdlib":
        from compression import zstd

        return zstd.compress(data, level=19)
    return zlib.compress(data, 9)


def choose_zstd_reader(zstandard: bool, stdlib_zstd: bool) -> ZstdReader | None:
    """Pick a Zstandard reader, preferring the third-party package the writer prefers.

    Parameters
    ----------
    zstandard : bool
        Whether the third-party ``zstandard`` package imports.
    stdlib_zstd : bool
        Whether this interpreter has the ``_zstd`` extension behind ``compression.zstd``.

    Returns
    -------
    {"zstandard", "stdlib"} or None
        The reader to use, or None when neither is installed.
    """
    if zstandard:
        return "zstandard"
    if stdlib_zstd:
        return "stdlib"
    return None


def zstd_reader() -> ZstdReader | None:
    """Measure this process and choose its Zstandard reader.

    Returns
    -------
    {"zstandard", "stdlib"} or None
        The reader :func:`choose_zstd_reader` selects for this process.
    """
    return choose_zstd_reader(has_optional_module("zstandard"), stdlib_zstd_available())


def require_zstd_reader(reader: ZstdReader | None) -> ZstdReader:
    """Refuse a Zstandard section that this interpreter cannot read.

    Parameters
    ----------
    reader : {"zstandard", "stdlib"} or None
        Result of :func:`zstd_reader`.

    Returns
    -------
    {"zstandard", "stdlib"}
        The same reader.

    Raises
    ------
    ValueError
        If no Zstandard reader is installed.
    """
    if reader is None:
        raise ValueError("a zstd-compressed section needs compression.zstd or zstandard")
    return reader


def decode_zstd(blob: bytes, expected: int | None, reader: ZstdReader) -> bytes:
    """Decode one Zstandard frame and refuse a size the section does not declare.

    Parameters
    ----------
    blob : bytes
        One complete Zstandard frame.
    expected : int or None
        Declared uncompressed section size, or None when the caller has none.
    reader : {"zstandard", "stdlib"}
        Reader returned by :func:`require_zstd_reader`.

    Returns
    -------
    bytes
        The uncompressed frame.

    Raises
    ------
    ValueError
        If the frame declares another size, ends early, carries trailing bytes or
        decodes to another size than ``expected``.
    """
    if reader == "zstandard":
        import zstandard

        size = zstandard.frame_content_size(blob)
        if expected is not None and size >= 0 and size != expected:
            raise ValueError("zstd frame size differs from the section size")
        bound = 0 if expected is None else expected
        restored = bytes(
            zstandard.ZstdDecompressor().decompress(
                blob, max_output_size=bound, allow_extra_data=False
            )
        )
    else:
        from compression import zstd

        declared = zstd.get_frame_info(blob).decompressed_size
        if expected is not None and declared is not None and declared != expected:
            raise ValueError("zstd frame size differs from the section size")
        decompressor = zstd.ZstdDecompressor()
        restored = decompressor.decompress(blob, max_length=-1 if expected is None else expected)
        if not decompressor.eof or decompressor.unused_data:
            raise ValueError("incomplete or trailing zstd bytes")
    if expected is not None and len(restored) != expected:
        raise ValueError("wrong uncompressed section size")
    return restored


def inflate(blob: bytes, expected: int | None = None) -> bytes:
    """Decompress one zstd or zlib frame within a section's declared byte budget.

    Parameters
    ----------
    blob : bytes
        One compressed section, recognised by the Zstandard frame magic.
    expected : int or None, optional
        Declared uncompressed section size.

    Returns
    -------
    bytes
        The uncompressed section.

    Raises
    ------
    ValueError
        If no Zstandard reader is installed for a Zstandard frame, or the section is
        damaged, incomplete, followed by other bytes or of another size.
    """
    reader = require_zstd_reader(zstd_reader()) if blob[:4] == ZSTD_MAGIC else None
    try:
        if reader is not None:
            restored = decode_zstd(blob, expected, reader)
        else:
            stream = zlib.decompressobj()
            bound = 0 if expected is None else expected + 1
            restored = stream.decompress(blob, bound)
            if not stream.eof or stream.unused_data:
                raise ValueError("incomplete or trailing zlib bytes")
        if expected is not None and len(restored) != expected:
            raise ValueError("wrong uncompressed section size")
        return restored
    except Exception as exc:  # zlib, zstandard and compression.zstd errors share no base class
        raise ValueError(f"compressed WaveformCodec section is corrupted: {exc}") from exc
