# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPQC from former test_intelligence_security_and_compliance.py

"""Focused suite: TestPQC from former test_intelligence_security_and_compliance.py."""

from __future__ import annotations

import unittest

from sc_neurocore.compiler.intelligence import (
    protect_ip_pqc,
)


class TestPQC(unittest.TestCase):
    """Honest content-digest and unimplemented PQC boundary tests."""

    def test_basic(self) -> None:
        """Default call returns a SHA3-256 content digest without claiming PQC signing."""
        r = protect_ip_pqc("sc_lif", {"v": "a"})
        self.assertFalse(r.quantum_safe)
        self.assertFalse(r.cryptographic_signature)
        self.assertEqual(r.algorithm, "SHA3-256-digest-only")
        self.assertEqual(r.requested_algorithm, "CRYSTALS-Dilithium")
        self.assertEqual(r.signature_hex, "")
        self.assertEqual(r.key_size_bits, 0)
        self.assertEqual(len(r.digest_hex), 64)

    def test_security_levels(self) -> None:
        """Valid security levels are recorded and distinct in the canonical digest."""
        r2 = protect_ip_pqc("m", {"v": "a"}, security_level=2)
        r5 = protect_ip_pqc("m", {"v": "a"}, security_level=5)
        self.assertEqual(r2.security_level, 2)
        self.assertEqual(r5.security_level, 5)
        self.assertNotEqual(r2.digest_hex, r5.digest_hex)

    def test_deterministic(self) -> None:
        """The same module and equation values produce the same digest; value changes differ."""
        r1 = protect_ip_pqc("m", {"v": "a"})
        r2 = protect_ip_pqc("m", {"v": "a"})
        r3 = protect_ip_pqc("m", {"v": "b"})
        self.assertEqual(r1.digest_hex, r2.digest_hex)
        self.assertNotEqual(r1.digest_hex, r3.digest_hex)
