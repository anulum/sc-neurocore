# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio cross-runtime evidence seal

"""One digest that means the same thing on the server and in the browser.

Every Studio evidence lane sealed its payloads with ``json.dumps(...,
sort_keys=True)`` and the digest of that text. That text is Python's, not
JSON's. Measured on the real surface before this module existed: a model run of
``AdExNeuron`` recorded ``result_sha256``
``771d8e51…``; the identical payload, after the round trip every exported
artefact makes through the operator's browser, re-sealed to ``813d3005…``.
The values were unchanged — Python compared the two payloads equal — but
``1.0`` had come back as ``1``, ``-70.0`` as ``-70`` and ``1e-07`` as
``1e-7``. No verifier could exist: checking a recorded seal against a
browser-supplied payload would have failed for every honest run.

The seal here is defined over *values*, not over one runtime's rendering of
them. A number is written in one normal form that both runtimes reach from the
same double, keys are ordered by code point rather than by UTF-16 unit, strings
carry the minimal RFC 8259 escapes, and anything that cannot survive the trip
intact — a non-finite float, a non-seed integer no double holds exactly, an
unpaired surrogate — is refused instead of silently altered. Integer seed
fields use their original JSON digits, retained by the browser seed codec.

``studio/frontend/src/evidenceSeal.ts`` is the byte-identical counterpart.
Neither runtime can perform the other's JSON round trip, so parity is carried
by two committed corpora that both read —
``studio/frontend/src/evidenceSealVectors.json`` (the cases a person would
write down) and ``evidenceSealRandomVectors.json`` (1024 doubles drawn as bit
patterns, written by ``tools/generate_evidence_seal_vectors.py``). Each side
parses the same JSON with its own parser and must reach the same canonical
text. ``tests/test_studio_evidence_seal.py`` holds this side and the freshness
of the corpora; ``evidenceSeal.test.ts`` holds the other and additionally puts
every vector through a real ``JSON.parse(JSON.stringify(...))`` before sealing
it, which is the browser round trip itself.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
import hashlib
import math

from sc_neurocore.studio.evidence_refusals import EvidenceRefusal

#: Contract version of the canonical form. A change to the normal form is a
#: change of digest for the same value, so it takes a new version.
EVIDENCE_SEAL_SCHEMA_VERSION = "studio.evidence-seal.v1"

#: Digest algorithm named in every receipt that carries a seal.
EVIDENCE_SEAL_ALGORITHM = "sha256"


_SHORT_ESCAPES = {
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
    '"': '\\"',
    "\\": "\\\\",
}


class EvidenceSealError(EvidenceRefusal, ValueError):
    """Raised when a value cannot be sealed identically in both runtimes."""


def seal_sha256(value: object) -> str:
    """Return the SHA-256 digest of the canonical form of ``value``.

    Parameters
    ----------
    value : object
        Any JSON-shaped value: ``None``, ``bool``, ``int``, ``float``, ``str``,
        a mapping with string keys, or a sequence of the same.

    Returns
    -------
    str
        Lowercase 64-character hexadecimal digest.

    Raises
    ------
    EvidenceSealError
        If the value contains anything that would not survive a JSON round
        trip through the browser unchanged.
    """
    return hashlib.sha256(canonical_seal_text(value).encode("utf-8")).hexdigest()


def canonical_seal_text(value: object) -> str:
    """Return the canonical JSON text used as the seal input.

    Parameters
    ----------
    value : object
        The value to encode.

    Returns
    -------
    str
        Canonical JSON: object keys in code-point order, no insignificant
        whitespace, numbers in the shared normal form, minimal string escapes.

    Raises
    ------
    EvidenceSealError
        If the value is not JSON-shaped, carries a non-finite float, an integer
        outside a seed field that no double holds exactly, or an unpaired surrogate.
    """
    parts: list[str] = []
    _encode(value, parts)
    return "".join(parts)


def whole_double(value: int) -> int | None:
    """Return the whole double that an integer read from JSON stands for.

    A browser writes a whole double below ``1e21`` as its shortest digits
    followed by zeros: ``75052641966294040576.0`` leaves it as
    ``75052641966294040000``. Python reads that text as an integer of its own,
    although both name the same double. An integer therefore stands for its
    nearest double when it equals that double or carries exactly those digits.

    Parameters
    ----------
    value : int
        Integer as a JSON parser returned it.

    Returns
    -------
    int | None
        Exact value of the double, or None when the digits belong to no double,
        as in ``2**53 + 1``.
    """
    try:
        double = float(value)
    except OverflowError:
        return None
    if value in (int(double), int(Decimal(repr(double)))):
        return int(double)
    return None


def _encode(value: object, parts: list[str], *, exact_seed: bool = False) -> None:
    """Append one value under its numeric field contract.

    Parameters
    ----------
    value : object
        JSON-shaped value to encode.
    parts : list of str
        Canonical token accumulator.
    exact_seed : bool
        Whether this scalar is an integer seed carried by the exact JSON codec.
    """
    if value is None:
        parts.append("null")
        return
    if isinstance(value, bool):
        parts.append("true" if value else "false")
        return
    if isinstance(value, int):
        parts.append(_canonical_integer(value, exact_seed=exact_seed))
        return
    if isinstance(value, float):
        parts.append(_canonical_float(value))
        return
    if isinstance(value, str):
        parts.append(_canonical_string(value))
        return
    if isinstance(value, Mapping):
        _encode_mapping(value, parts)
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        _encode_sequence(value, parts)
        return
    raise EvidenceSealError(f"{type(value).__name__} is not a sealable JSON value.")


def _encode_mapping(value: Mapping[object, object], parts: list[str]) -> None:
    """Append a mapping with sorted keys and exact integer seed fields.

    Parameters
    ----------
    value : Mapping
        Object whose keys must be strings.
    parts : list of str
        Canonical token accumulator.
    """
    keys: list[str] = []
    for key in value:
        if not isinstance(key, str):
            raise EvidenceSealError("A sealable object key must be a string.")
        keys.append(key)
    parts.append("{")
    for index, key in enumerate(sorted(keys, key=_code_points)):
        if index:
            parts.append(",")
        parts.append(_canonical_string(key))
        parts.append(":")
        _encode(value[key], parts, exact_seed=key == "seed")
    parts.append("}")


def _encode_sequence(value: Sequence[object], parts: list[str]) -> None:
    parts.append("[")
    for index, item in enumerate(value):
        if index:
            parts.append(",")
        _encode(item, parts)
    parts.append("]")


def _code_points(value: str) -> tuple[int, ...]:
    """Return the code points of ``value`` for runtime-independent ordering.

    Python orders strings by code point and JavaScript by UTF-16 code unit; the
    two disagree above the basic multilingual plane. Ordering by this key makes
    both runtimes agree.
    """
    return tuple(ord(character) for character in value)


def _canonical_integer(value: int, *, exact_seed: bool = False) -> str:
    """Return an exact seed token or a binary64-compatible integer token.

    Parameters
    ----------
    value : int
        Integer to encode without rounding.
    exact_seed : bool
        Seed fields retain original integer digits through the browser codec.
        Other integer fields keep the existing binary64 representability guard.

    Returns
    -------
    str
        Decimal digits of the seed, or of the whole double the integer stands for.

    Raises
    ------
    EvidenceSealError
        If a non-seed integer cannot survive binary64 transport exactly.
    """
    if exact_seed:
        return str(value)
    whole = whole_double(value)
    if whole is None:
        raise EvidenceSealError(
            f"Integer {value} is not carried exactly by a JSON number; "
            "seal it as a string if it must be preserved."
        )
    return str(whole)


def _canonical_float(value: float) -> str:
    """Return the normal form of a finite double.

    An integral double is written as the integer it equals, because that is
    what the browser sends back for it. Any other double is written in
    scientific form built from its shortest round-tripping digits, which both
    runtimes produce identically from the same double.
    """
    if not math.isfinite(value):
        raise EvidenceSealError(f"{value!r} is not a sealable JSON number.")
    if value.is_integer():
        return str(int(value))
    significand, _, exponent_text = repr(abs(value)).partition("e")
    integer_text, _, fraction = significand.partition(".")
    # The shortest round-tripping form never ends in a redundant zero, in either
    # runtime, so only the leading zeros of a value below one are dropped.
    digits = f"{integer_text}{fraction}".lstrip("0")
    exponent = int(exponent_text or 0) - len(fraction) + len(digits) - 1
    mantissa = f"{digits[0]}.{digits[1:]}" if len(digits) > 1 else digits
    return f"{'-' if value < 0 else ''}{mantissa}e{exponent}"


def _canonical_string(value: str) -> str:
    parts = ['"']
    for character in value:
        escape = _SHORT_ESCAPES.get(character)
        if escape is not None:
            parts.append(escape)
            continue
        code_point = ord(character)
        if code_point < 0x20:
            parts.append(f"\\u{code_point:04x}")
            continue
        if 0xD800 <= code_point <= 0xDFFF:
            raise EvidenceSealError("A sealable string must not contain an unpaired surrogate.")
        parts.append(character)
    parts.append('"')
    return "".join(parts)


__all__ = [
    "EVIDENCE_SEAL_ALGORITHM",
    "EVIDENCE_SEAL_SCHEMA_VERSION",
    "EvidenceSealError",
    "canonical_seal_text",
    "seal_sha256",
    "whole_double",
]
