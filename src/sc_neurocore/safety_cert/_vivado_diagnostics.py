# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Failure diagnostics from Vivado batch logs

"""Keep the first Vivado errors when the final output is a resource summary."""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO

_LIMIT = 600


def _failure_lines(stream: BinaryIO) -> list[bytes]:
    """Collect distinct errors in order, followed by the failing design command."""
    errors: list[bytes] = []
    stage = b""
    size = 0
    start = True
    while chunk := stream.readline(_LIMIT):
        line = chunk.strip()
        if start and line.startswith(b"ERROR:") and line not in errors:
            errors.append(line)
            size += len(line) + 1
            if size >= _LIMIT:
                break
        elif start and line.endswith(b"_design failed"):
            stage = line
        # A continuation of a long line cannot introduce a new diagnostic.
        start = chunk.endswith(b"\n")
    if errors and stage and stage not in errors:
        errors.append(stage)
    return errors


def vivado_log_excerpt(log: Path) -> str:
    """Extract up to 600 bytes of diagnostic text from a failed Vivado run.

    Parameters
    ----------
    log : Path
        Combined standard output and error of the batch process.

    Returns
    -------
    str
        The first distinct error lines, the failing design command and as many
        final complete lines as fit. Without an error line, keep the original
        600-byte tail. Invalid UTF-8 is replaced after selecting the bytes.
    """
    with log.open("rb", buffering=8192) as stream:
        errors = _failure_lines(stream)
        length = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, length - _LIMIT - 1))
        tail = stream.read(_LIMIT + 1)
    if not errors:
        return tail[-_LIMIT:].decode("utf-8", errors="replace").strip()

    if len(tail) > _LIMIT:
        tail = tail.partition(b"\n")[2]
    first = b"\n".join(errors)
    remaining = _LIMIT - len(first)
    context = []
    for line in reversed(tail.splitlines()):
        if line.strip() in errors:
            continue
        remaining -= len(line) + 1
        if remaining < 0:
            break
        context.append(line)
    excerpt = b"\n".join([first, *reversed(context)])
    return excerpt[:_LIMIT].decode("utf-8", errors="replace").strip()
