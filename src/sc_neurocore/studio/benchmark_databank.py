# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bounded benchmark contribution persistence

"""Apply byte, record and page budgets while serialising databank access."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

from sc_neurocore.studio.appended_lines import append_line
from sc_neurocore.studio.workspace_lock import workspace_lock

DEFAULT_DATABANK_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_DATABANK_MAX_RECORDS = 10_000
MAX_DATABANK_PAGE_SIZE = 1000
MAX_DATABANK_RECORD_BYTES = 1024 * 1024


class BenchmarkDatabankCapacityError(ValueError):
    """A declared storage or record budget refused an operation without writing."""

    def __init__(self, *, record_too_large: bool = False) -> None:
        self.status_code = 413 if record_too_large else 507
        super().__init__(
            "benchmark_record_too_large" if record_too_large else "benchmark_databank_full"
        )


class BenchmarkDatabankDamaged(ValueError):
    """A stored line holds no contribution; nothing is read or added until it is repaired.

    Its text names the line and never what is stored there.
    """

    def to_public_detail(self) -> dict[str, str]:
        """Return the public error detail, which holds no path and no stored text."""
        return {
            "error": "benchmark_databank_damaged",
            "reason": f"{self}. No contribution was shown or added, and the file is unchanged.",
        }


class _Stored(NamedTuple):
    """The lines of the store that hold something, each with its number, and its size."""

    rows: list[tuple[int, bytes]]
    size: int
    complete: bool


def _read_records(path: Path, *, max_bytes: int, max_records: int) -> _Stored:
    """Read JSONL bytes within both budgets before parsing or admitting an append."""
    if max_bytes <= 0 or max_records <= 0:
        raise ValueError("Benchmark databank budgets must be positive.")
    rows: list[tuple[int, bytes]] = []
    total = number = 0
    last = b"\n"
    if not path.exists():
        return _Stored(rows, total, complete=True)
    with path.open("rb") as stream:
        if stream.seek(0, 2) > max_bytes:
            raise BenchmarkDatabankCapacityError()
        stream.seek(0)
        while line := stream.readline(min(MAX_DATABANK_RECORD_BYTES, max_bytes) + 1):
            total, number, last = total + len(line), number + 1, line
            if total > max_bytes or len(line) > MAX_DATABANK_RECORD_BYTES:
                raise BenchmarkDatabankCapacityError()
            if line.strip():
                if len(rows) >= max_records:
                    raise BenchmarkDatabankCapacityError()
                rows.append((number, line))
    return _Stored(rows, total, last.endswith(b"\n"))


def append_databank(
    path: Path,
    payload: dict[str, Any],
    *,
    max_bytes: int = DEFAULT_DATABANK_MAX_BYTES,
    max_records: int = DEFAULT_DATABANK_MAX_RECORDS,
) -> None:
    """Append one complete record only if it fits both store budgets.

    A process-shared lock covers the capacity check and append. A refusal and
    a failed write leave existing bytes unchanged. Each JSON record is also
    limited to one MiB, independent of the total store budget.

    Parameters
    ----------
    path : Path
        File of the store; it is made when it does not exist.
    payload : dict[str, Any]
        The record.
    max_bytes : int, default=DEFAULT_DATABANK_MAX_BYTES
        Byte budget of the store.
    max_records : int, default=DEFAULT_DATABANK_MAX_RECORDS
        Record budget of the store.

    Raises
    ------
    BenchmarkDatabankCapacityError
        The record is too long, or it does not fit one of the budgets.
    BenchmarkDatabankDamaged
        A stored line holds no contribution.
    OSError
        The record could not be stored; the file is as it was before.
    """
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) + 1 > min(max_bytes, MAX_DATABANK_RECORD_BYTES):
        raise BenchmarkDatabankCapacityError(record_too_large=True)
    canonical = path.expanduser().resolve()
    with workspace_lock(canonical.parent, f"benchmark-{canonical.name}"):
        stored = _read_records(canonical, max_bytes=max_bytes, max_records=max_records)
        for number, line in stored.rows:
            _record(number, line)
        size = stored.size + (0 if stored.complete else 1) + len(encoded) + 1
        if len(stored.rows) >= max_records or size > max_bytes:
            raise BenchmarkDatabankCapacityError()
        append_line(canonical, encoded)


def _record(number: int, line: bytes) -> dict[str, Any]:
    """Parse one stored line, which holds one object."""
    damaged = f"line {number} of the benchmark databank holds no complete contribution"
    try:
        record: object = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise BenchmarkDatabankDamaged(damaged) from exc
    if not isinstance(record, dict):
        raise BenchmarkDatabankDamaged(damaged)
    return record


def require_page(limit: int, offset: int, max_records: int) -> None:
    """Refuse a page outside the supported bounds.

    Parameters
    ----------
    limit : int
        Most records of the page, 1 to :data:`MAX_DATABANK_PAGE_SIZE`.
    offset : int
        Records before the page, 0 to ``max_records``.
    max_records : int
        Record budget of the store.

    Raises
    ------
    ValueError
        One of the bounds is exceeded.
    """
    if not 1 <= limit <= MAX_DATABANK_PAGE_SIZE or not 0 <= offset <= max_records:
        raise ValueError("Benchmark databank page is outside the supported bounds.")


def iterate_databank(path: Path, *, max_bytes: int, max_records: int) -> Iterator[dict[str, Any]]:
    """Yield every stored record in the order of arrival.

    Parameters
    ----------
    path : Path
        File of the store; one that does not exist holds nothing.
    max_bytes : int
        Byte budget of the store.
    max_records : int
        Record budget of the store.

    Yields
    ------
    dict[str, Any]
        One record. The lines are read under the lock before the first one is given.

    Raises
    ------
    BenchmarkDatabankCapacityError
        The store is beyond one of its budgets.
    BenchmarkDatabankDamaged
        A stored line holds no contribution.
    ValueError
        A budget is not positive.
    """
    canonical = path.expanduser().resolve()
    if not canonical.exists():
        return
    with workspace_lock(canonical.parent, f"benchmark-{canonical.name}"):
        stored = _read_records(canonical, max_bytes=max_bytes, max_records=max_records)
    for number, line in stored.rows:
        yield _record(number, line)


def read_databank(
    path: Path,
    *,
    limit: int = 100,
    offset: int = 0,
    max_bytes: int = DEFAULT_DATABANK_MAX_BYTES,
    max_records: int = DEFAULT_DATABANK_MAX_RECORDS,
) -> list[dict[str, Any]]:
    """Read one finite page while refusing a store beyond its declared budgets."""
    require_page(limit, offset, max_records)
    canonical = path.expanduser().resolve()
    if not canonical.exists():
        return []
    with workspace_lock(canonical.parent, f"benchmark-{canonical.name}"):
        stored = _read_records(canonical, max_bytes=max_bytes, max_records=max_records)
        return [_record(number, line) for number, line in stored.rows[offset : offset + limit]]
