#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Lossless file benchmark commands

"""Command templates for the waveform lossless file comparison."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

_ZLIB = (
    "from pathlib import Path; import sys, zlib; "
    "data = Path(sys.argv[2]).read_bytes(); "
    "out = zlib.compress(data, 9) if sys.argv[1] == 'encode' else zlib.decompress(data); "
    "Path(sys.argv[3]).write_bytes(out)"
)


@dataclass(frozen=True)
class Method:
    """Command templates and the expected output representation."""

    name: str
    settings: str
    suffix: str
    encode: tuple[str, ...]
    decode: tuple[str, ...]
    backend: str | None = None
    writes_stdout: bool = False


def methods() -> tuple[Method, ...]:
    """Return the complete file comparison with its exact executable presets."""
    waveform = tuple(
        Method(
            "Framed WFC2",
            f"{variant} / {backend}",
            ".sc-codec",
            tuple(
                (
                    f"sc-neurocore codec encode {{input}} {{archive}} --codec waveform "
                    f"--variant {variant} --backend {backend} --frame-rows 4096"
                ).split()
            ),
            tuple(
                (
                    f"sc-neurocore codec decode {{archive}} {{decoded}} --field waveform "
                    f"--backend {backend}"
                ).split()
            ),
            backend,
        )
        for variant in ("lossless", "lossless_rice")
        for backend in ("python", "rust")
    )
    return waveform + (
        Method(
            "FLAC",
            "-8, no padding or seek table",
            ".flac",
            (
                "flac",
                "--silent",
                "-8",
                "--no-padding",
                "--no-seektable",
                "-o",
                "{archive}",
                "{input}",
            ),
            ("flac", "--silent", "-d", "-o", "{decoded}", "{archive}"),
        ),
        Method(
            "WavPack",
            "-hh -x6, lossless",
            ".wv",
            ("wavpack", "-q", "-hh", "-x6", "{input}", "-o", "{archive}"),
            ("wvunpack", "-q", "{archive}", "-o", "{decoded}"),
        ),
        Method(
            "Zstandard",
            "-19, single thread",
            ".zst",
            ("zstd", "-q", "-19", "--single-thread", "-o", "{archive}", "{input}"),
            ("zstd", "-q", "-d", "-o", "{decoded}", "{archive}"),
        ),
        Method(
            "zlib",
            "level 9, zlib frame",
            ".zlib",
            ("python", "-I", "-c", _ZLIB, "encode", "{input}", "{archive}"),
            ("python", "-I", "-c", _ZLIB, "decode", "{archive}", "{decoded}"),
        ),
        Method(
            "xz",
            "-9e, one thread",
            ".xz",
            ("xz", "-9e", "--threads=1", "-c", "{input}"),
            ("xz", "-d", "--threads=1", "-c", "{archive}"),
            writes_stdout=True,
        ),
    )


def run(argv: tuple[str, ...], destination: Path | None = None) -> bytes:
    """Run one file encoder or decoder and return its captured standard output.

    Parameters
    ----------
    argv : tuple of str
        The executable and its arguments.
    destination : pathlib.Path or None
        Direct standard output to a new file for stream-oriented commands.

    Raises
    ------
    RuntimeError
        The executable returned a failure.
    """
    if destination is None:
        process = subprocess.run(argv, capture_output=True, check=False)
    else:
        with destination.open("xb") as stream:
            process = subprocess.run(argv, stdout=stream, stderr=subprocess.PIPE, check=False)
    if process.returncode:
        raise RuntimeError(
            f"{Path(argv[0]).name}: {process.stderr.decode(errors='replace').strip()}"
        )
    return process.stdout or b""
