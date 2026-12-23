# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio audit integrity helpers

"""Integrity, quarantine, and export helpers for the Studio JSONL audit sink."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from sc_neurocore.studio.platform.policy_models import (
    _AuditIntegrityReport,
    AuditSinkError,
)


_TAIL_BYTES = 8192


def _last_row(log: Path) -> bytes:
    """Return the last row of a log that is not blank, or nothing, however long the log is."""
    tail = b""
    with log.open("rb") as rows:
        position = rows.seek(0, os.SEEK_END)
        while position:
            start = max(0, position - _TAIL_BYTES)
            rows.seek(start)
            tail = rows.read(position - start) + tail
            position = start
            # the row is whole once the end of the row before it is in sight
            _, found, last = tail.rstrip().rpartition(b"\n")
            if found:
                return last
    return tail.strip()


class _UnreadableAuditError(AuditSinkError):
    """Retained rows that cannot be read, with the public name of the reason.

    The reason travels with the refusal: another request may change the sink's last error before
    the one that was refused has read it.
    """

    def __init__(self, reason: str) -> None:
        super().__init__("Studio audit export failed.")
        self.reason = reason


class _JsonlAuditIntegrityMixin:
    """Internal integrity operations shared by the concrete JSONL audit sink."""

    _path: Path
    _last_error: str | None

    def _export_texts(self) -> list[str]:
        """Return the contents of the retained logs from oldest to newest."""
        raise NotImplementedError  # pragma: no cover - subclass contract

    def _raw_export_rows(self) -> list[dict[object, object]]:
        """Load retained JSON objects before scalar public-value validation."""
        rows: list[dict[object, object]] = []
        try:
            for text in self._export_texts():
                for line in text.splitlines():
                    if not line.strip():
                        continue
                    parsed = json.loads(line)
                    if not isinstance(parsed, dict):
                        raise self._unreadable("AuditExportInvalidRow")
                    rows.append(parsed)
        except ValueError as exc:
            raise self._unreadable("AuditExportInvalidJson") from exc
        except OSError as exc:
            raise self._unreadable(type(exc).__name__) from exc
        return rows

    def _unreadable(self, reason: str) -> _UnreadableAuditError:
        """Keep the reason as the sink's last error and return the refusal that names it."""
        self._last_error = reason
        return _UnreadableAuditError(reason)

    def _public_export_row(self, parsed: dict[object, object]) -> dict[str, str | None]:
        """Validate and narrow one retained row to its public scalar shape."""
        row: dict[str, str | None] = {}
        for key, value in parsed.items():
            if not isinstance(key, str) or not (isinstance(value, str) or value is None):
                raise self._unreadable("AuditExportInvalidRow")
            row[key] = value
        return row

    def _verify_integrity(self) -> _AuditIntegrityReport:
        """Read the retained logs and verify their rows."""
        try:
            rows = [self._public_export_row(row) for row in self._raw_export_rows()]
        except _UnreadableAuditError as refusal:
            return _AuditIntegrityReport(False, refusal.reason, None)
        return self._verify_rows(rows)

    def _verify_rows(self, rows: list[dict[str, str | None]]) -> _AuditIntegrityReport:
        """Verify row hashes and chain continuity across the retained rows."""
        previous_hash: str | None = None
        latest_hash: str | None = None
        quarantined_event_count = 0
        quarantine_reason: str | None = None
        for index, row in enumerate(rows):
            event_hash = row.get("event_hash")
            if event_hash is None:
                quarantined_event_count += 1
                quarantine_reason = "legacy_or_unverifiable_rows"
                previous_hash = None
                continue
            expected_hash = self._event_hash(row)
            if event_hash != expected_hash:
                return _AuditIntegrityReport(
                    False,
                    "AuditIntegrityHashMismatch",
                    latest_hash,
                    retained_event_count=len(rows),
                    quarantined_event_count=len(rows) - index,
                    quarantine_reason="tampered_or_corrupt_rows",
                )
            previous_event_hash = row.get("previous_event_hash")
            if index > 0 and previous_event_hash != previous_hash:
                return _AuditIntegrityReport(
                    False,
                    "AuditIntegrityChainMismatch",
                    latest_hash,
                    retained_event_count=len(rows),
                    quarantined_event_count=len(rows) - index,
                    quarantine_reason="chain_break_rows",
                )
            previous_hash = event_hash
            latest_hash = event_hash
        if quarantined_event_count:
            return _AuditIntegrityReport(
                False,
                "AuditIntegrityMissingHash",
                latest_hash,
                retained_event_count=len(rows),
                quarantined_event_count=quarantined_event_count,
                quarantine_reason=quarantine_reason,
            )
        return _AuditIntegrityReport(
            True,
            None,
            latest_hash,
            retained_event_count=len(rows),
        )

    def _quarantine_export_rows(
        self,
        rows: list[dict[str, str | None]],
    ) -> list[dict[str, str | None]]:
        """Select legacy, corrupt, or chain-broken rows for quarantine."""
        quarantined_rows: list[dict[str, str | None]] = []
        previous_hash: str | None = None
        for index, row in enumerate(rows):
            event_hash = row.get("event_hash")
            if event_hash is None:
                quarantined_rows.append(
                    {
                        **row,
                        "quarantine_reason": "legacy_or_unverifiable_rows",
                    }
                )
                previous_hash = None
                continue
            row_quarantine_reason = self._row_quarantine_reason(
                row,
                event_hash=event_hash,
                previous_hash=previous_hash,
                requires_previous_hash=index > 0,
            )
            if row_quarantine_reason is not None:
                quarantined_rows.extend(
                    self._quarantine_tail(
                        rows[index:],
                        quarantine_reason=row_quarantine_reason,
                    )
                )
                break
            previous_hash = event_hash
        return quarantined_rows

    def _row_quarantine_reason(
        self,
        row: dict[str, str | None],
        *,
        event_hash: str,
        previous_hash: str | None,
        requires_previous_hash: bool,
    ) -> str | None:
        """Return the stable quarantine reason for one hashed row."""
        if event_hash != self._event_hash(row):
            return "tampered_or_corrupt_rows"
        if requires_previous_hash and row.get("previous_event_hash") != previous_hash:
            return "chain_break_rows"
        return None

    def _quarantine_tail(
        self,
        rows: list[dict[str, str | None]],
        *,
        quarantine_reason: str,
    ) -> list[dict[str, str | None]]:
        """Mark a broken row and every dependent successor for quarantine."""
        return [
            {
                **row,
                "quarantine_reason": quarantine_reason,
            }
            for row in rows
        ]

    @staticmethod
    def _quarantine_summary(rows: list[dict[str, str | None]]) -> str | None:
        """Summarize the distinct quarantine reasons in an export."""
        reasons = {
            row["quarantine_reason"] for row in rows if row.get("quarantine_reason") is not None
        }
        if not reasons:
            return None
        if len(reasons) == 1:
            return next(iter(reasons))
        return "multiple_quarantine_reasons"

    def _previous_event_hash(self) -> str | None:
        """Return the newest active-log hash, ignoring blank trailing rows.

        A last row that is no JSON object, or no text at all, raises ``ValueError``.
        """
        last_row = _last_row(self._path) if self._path.exists() else b""
        if not last_row:
            return None
        previous_row = json.loads(last_row.decode("utf-8"))
        if not isinstance(previous_row, dict):
            raise ValueError("The last audit row is not a JSON object.")
        previous_hash = previous_row.get("event_hash")
        return previous_hash if isinstance(previous_hash, str) else None

    @staticmethod
    def _event_hash(row: dict[str, str | None]) -> str:
        """Return the canonical SHA-256 digest for an unsigned audit row."""
        unsigned_row = dict(row)
        unsigned_row.pop("event_hash", None)
        canonical_row = json.dumps(
            unsigned_row,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(canonical_row).hexdigest()
