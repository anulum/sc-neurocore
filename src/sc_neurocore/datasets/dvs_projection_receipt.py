# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verified DVS projection receipt

"""Interpret a digest-pinned Bridge projection and bound its declared inventory."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from typing import Literal, TypeAlias

_DIGEST = re.compile(r"sha256:[a-f0-9]{64}")
_INTEGER = re.compile(r"0|-?[1-9][0-9]{0,18}")
_PERIOD = re.compile(r"[1-9][0-9]{0,255}(?:/[1-9][0-9]{0,255})?")
_COLUMNS = ("x", "y", "polarity", "milliseconds_from_origin")
_MAX_SIGNED = (1 << 63) - 1
DvsPolarity: TypeAlias = Literal["zero_one", "minus_plus"]


@dataclass(frozen=True, slots=True)
class DvsProjectionLimits:
    """Bound staged batches, the total physical input and the receipt in bytes."""

    total_bytes: int
    batch_bytes: int = 64 * 1024 * 1024
    receipt_bytes: int = 1024 * 1024
    batches: int = 4096

    def __post_init__(self) -> None:
        """Require positive resource limits that fit a signed 64-bit count."""
        fields = self.total_bytes, self.batch_bytes, self.receipt_bytes, self.batches
        if any(type(value) is not int or not 0 < value <= _MAX_SIGNED for value in fields):
            raise ValueError("DVS projection limits must be positive signed64 integers")


@dataclass(frozen=True, slots=True)
class DvsProjectionBatch:
    """Record the ordered file name, raw hash, byte extent and occurrence count."""

    path: str
    digest: str
    byte_length: int
    records: int


@dataclass(frozen=True, slots=True)
class DvsProjectionReceipt:
    """Describe the selected camera, clock, complete batch order and ancestry."""

    digest: str
    inventory_digest: str
    conversion_digest: str
    source_digest: str
    target_digest: str
    stream_id: int
    width: int
    height: int
    polarity: DvsPolarity
    clock_identity: str
    source_unit: str
    origin_ticks: int
    milliseconds_per_tick: Fraction
    source_records: int
    projected_records: int
    files: tuple[DvsProjectionBatch, ...]


def verify_projection_receipt(
    raw: bytes, *, expected_digest: str, limits: DvsProjectionLimits
) -> DvsProjectionReceipt:
    """Bind a physical receipt to its independent hash and validate its declared inventory.

    The digest must come from the operator's verified projection delivery.
    The receipt carries Bridge's evidence identities. This parser does not
    authenticate the upstream recording or select a trust registry.

    Parameters
    ----------
    raw : bytes
        Complete physical projection receipt.
    expected_digest : str
        Independently selected raw SHA-256 with the sha256 prefix.
    limits : DvsProjectionLimits
        Maximum receipt size and the physical file inventory bounds.

    Returns
    -------
    DvsProjectionReceipt
        Parsed camera fields, upstream identities and ordered raw batch pins.

    Raises
    ------
    ValueError
        The raw receipt, declared layout or any physical extent is refused.
    """
    digest = _digest(expected_digest)
    if len(raw) > min(limits.receipt_bytes, limits.total_bytes):
        raise ValueError("DVS projection receipt exceeds its byte budget")
    if "sha256:" + sha256(raw).hexdigest() != digest:
        raise ValueError("DVS projection receipt digest differs from the selected digest")
    try:
        decoded: object = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_constant
        )
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("DVS projection receipt must be a bounded UTF-8 JSON object") from exc
    data = _object(decoded)
    if (
        data.get("scope") != "verified_npy_dvs_projection"
        or data.get("status") != "projected"
        or data.get("columns") != list(_COLUMNS)
    ):
        raise ValueError("DVS projection receipt does not declare the selected dense camera layout")
    files = _batch_inventory(data.get("files"), limits, len(raw))
    records = _integer_text(data.get("projected_records"))
    source_records = _integer_text(data.get("source_records"))
    if records != sum(item.records for item in files) or not 0 <= records <= source_records:
        raise ValueError("DVS projection receipt record counts differ from its declared batches")
    polarity = data.get("polarity")
    if polarity not in ("zero_one", "minus_plus"):
        raise ValueError("DVS projection receipt declares an unknown polarity convention")
    period = _text(data.get("milliseconds_per_tick"))
    if not _PERIOD.fullmatch(period) or str(Fraction(period)) != period:
        raise ValueError("DVS projection period must be a canonical positive rational number")
    return DvsProjectionReceipt(
        digest=digest,
        inventory_digest=_reference(data.get("inventory_ref")),
        conversion_digest=_reference(data.get("conversion_ref"), "jcs_content"),
        source_digest=_reference(data.get("source_ref")),
        target_digest=_reference(data.get("target_ref")),
        stream_id=_bounded_integer(data.get("stream_id"), 0, 65535),
        width=_bounded_integer(data.get("width"), 1, 65536),
        height=_bounded_integer(data.get("height"), 1, 65536),
        polarity=polarity,
        clock_identity=_text(data.get("clock_identity")),
        source_unit=_text(data.get("source_unit")),
        origin_ticks=_integer_text(data.get("origin_ticks"), minimum=-(1 << 63)),
        milliseconds_per_tick=Fraction(period),
        source_records=source_records,
        projected_records=records,
        files=files,
    )


def _batch_inventory(
    items: object, limits: DvsProjectionLimits, receipt_bytes: int
) -> tuple[DvsProjectionBatch, ...]:
    """Validate ordinals, extents and the aggregate encoded byte allowance."""
    if not isinstance(items, list) or len(items) > limits.batches:
        raise ValueError("DVS projection batch inventory exceeds its selected file count")
    entries = []
    remaining = limits.total_bytes - receipt_bytes
    for ordinal, value in enumerate(items):
        row = _object(value)
        name = f"batch-{ordinal:06d}.npy"
        if row.get("path") != name or row.get("media_type") != "application/x-npy":
            raise ValueError("DVS projection batches must use their ordered local NPY filenames")
        length = _integer_text(row.get("byte_length"), minimum=1)
        records = _integer_text(row.get("records"), minimum=1)
        if not 32 * records < length <= min(limits.batch_bytes, remaining):
            raise ValueError("DVS projection batch exceeds its selected byte budget or extent")
        entries.append(DvsProjectionBatch(name, _reference(row), length, records))
        remaining -= length
    return tuple(entries)


def _reference(raw: object, basis: str = "raw_bytes") -> str:
    """Read a reference using its declared digest basis."""
    fields = _object(raw)
    if fields.get("digest_basis") != basis:
        raise ValueError("DVS projection reference uses an unexpected digest basis")
    return _digest(fields.get("digest"))


def _digest(value: object) -> str:
    """Require the explicit SHA-256 wire spelling."""
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ValueError("DVS projection references require a lowercase sha256 digest")
    return value


def _unique_object(items: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous JSON keys before accepting any value."""
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("DVS projection receipt contains duplicate JSON keys")
    return result


def _invalid_constant(value: str) -> object:
    """Refuse non-JSON numeric constants even in unused receipt metadata."""
    raise ValueError(f"DVS projection receipt contains invalid JSON constant {value}")


def _object(value: object) -> dict[str, object]:
    """Require a JSON object."""
    if not isinstance(value, dict):
        raise ValueError("DVS projection receipt requires JSON objects")
    return value


def _text(value: object) -> str:
    """Require a nonempty unambiguous string."""
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError("DVS projection receipt requires nonempty string fields")
    return value


def _bounded_integer(value: object, minimum: int, maximum: int) -> int:
    """Validate a JSON integer without admitting Boolean coercion."""
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("DVS projection integer is outside its declared field range")
    return value


def _integer_text(value: object, *, minimum: int = 0) -> int:
    """Parse Bridge's canonical decimal representation of an integral value."""
    if not isinstance(value, str) or not _INTEGER.fullmatch(value):
        raise ValueError("DVS projection receipt requires canonical decimal integers")
    return _bounded_integer(int(value), minimum, _MAX_SIGNED)
