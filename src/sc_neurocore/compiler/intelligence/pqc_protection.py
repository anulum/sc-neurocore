# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Post-quantum protection (content-digest disclosure)

"""IP content-digest helper and explicit post-quantum signing boundary.

``sc-neurocore`` does not ship a FIPS 204 (ML-DSA / CRYSTALS-Dilithium)
cryptographic signer. :func:`protect_ip_pqc` therefore computes a full
canonical SHA3-256 content digest over both equation keys and expressions,
reports ``quantum_safe=False``, ``cryptographic_signature=False``,
``signature_hex=""``, and ``key_size_bits=0``, and raises
:class:`NotImplementedError` when ``require_pqc=True`` is requested.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from typing import Final

_VALID_SECURITY_LEVELS: Final[frozenset[int]] = frozenset({2, 3, 5})
_DIGEST_ALGORITHM: Final[str] = "SHA3-256-digest-only"
_UNIMPLEMENTED_NOTICE: Final[str] = (
    "Cryptographic post-quantum signing (FIPS 204 / ML-DSA) is not implemented "
    "in sc-neurocore; digest_hex is an unauthenticated SHA3-256 content digest "
    "only. Use an external FIPS 204 implementation or a signed Evidence "
    "Manifest Toolkit bundle for cryptographic signatures."
)


@dataclass(frozen=True)
class PQCProtection:
    """Content-digest record with explicit disclosure that PQC signing is absent.

    Attributes
    ----------
    algorithm : str
        Always ``"SHA3-256-digest-only"`` because no PQC signing primitive is
        executed.
    signature_hex : str
        Always ``""`` because no cryptographic signature is produced.
    key_size_bits : int
        Always ``0`` because no cryptographic key material is generated or used.
    quantum_safe : bool
        Always ``False`` because an unauthenticated hash is not a post-quantum
        signature.
    digest_hex : str
        Full 64-character lowercase SHA3-256 hexadecimal digest over the
        canonical JSON representation of the module name, all equation
        key-value pairs, requested algorithm, and security level.
    requested_algorithm : str
        Algorithm name requested by the caller (recorded for traceability, not
        executed).
    security_level : int
        Validated NIST security level category (``2``, ``3``, or ``5``).
    cryptographic_signature : bool
        Always ``False``; distinguishes this digest from a keyed signature.
    notice : str
        Plain-English disclosure of the unimplemented cryptographic boundary.
    """

    algorithm: str
    signature_hex: str
    key_size_bits: int
    quantum_safe: bool
    digest_hex: str
    requested_algorithm: str
    security_level: int
    cryptographic_signature: bool
    notice: str


def protect_ip_pqc(
    module_name: str,
    equations: Mapping[str, str],
    *,
    algorithm: str = "CRYSTALS-Dilithium",
    security_level: int = 3,
    require_pqc: bool = False,
) -> PQCProtection:
    """Compute a canonical SHA3-256 IP content digest without claiming PQC signing.

    Because no FIPS 204 (ML-DSA / CRYSTALS-Dilithium) key generation or signing
    primitive is implemented in ``sc-neurocore``, this function never fabricates
    a signature or claims ``quantum_safe=True``. Pass ``require_pqc=True`` to
    fail closed with :class:`NotImplementedError`.

    Parameters
    ----------
    module_name : str
        Identifier of the compiled IP module.
    equations : mapping of str to str
        Mapping from state variable names to equation expressions. Both keys
        and expression values are included in the canonical SHA3-256 digest.
    algorithm : str, default="CRYSTALS-Dilithium"
        Requested PQC algorithm label recorded in ``requested_algorithm``.
    security_level : int, default=3
        Requested NIST security category; must be ``2``, ``3``, or ``5``.
    require_pqc : bool, default=False
        When ``True``, fail closed with :class:`NotImplementedError` because no
        cryptographic PQC signer is implemented.

    Returns
    -------
    PQCProtection
        Honest content-digest record with ``quantum_safe=False``,
        ``cryptographic_signature=False``, ``signature_hex=""``,
        ``key_size_bits=0``, and a 64-character SHA3-256 ``digest_hex``.

    Raises
    ------
    ValueError
        If ``security_level`` is not one of ``2``, ``3``, or ``5`` (or is a
        boolean).
    NotImplementedError
        If ``require_pqc=True`` is requested.
    """
    if isinstance(security_level, bool) or security_level not in _VALID_SECURITY_LEVELS:
        raise ValueError(f"Unsupported security_level {security_level!r}; expected one of 2, 3, 5")
    if require_pqc:
        raise NotImplementedError(_UNIMPLEMENTED_NOTICE)

    canonical_payload = json.dumps(
        {
            "module_name": module_name,
            "requested_algorithm": algorithm,
            "security_level": security_level,
            "equations": sorted(equations.items()),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    digest = hashlib.sha3_256(canonical_payload).hexdigest()

    return PQCProtection(
        algorithm=_DIGEST_ALGORITHM,
        signature_hex="",
        key_size_bits=0,
        quantum_safe=False,
        digest_hex=digest,
        requested_algorithm=algorithm,
        security_level=security_level,
        cryptographic_signature=False,
        notice=_UNIMPLEMENTED_NOTICE,
    )
