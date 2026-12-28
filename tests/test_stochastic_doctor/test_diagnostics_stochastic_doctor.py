# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Audit of bitstreams and layers by the stochastic doctor

"""Estimate, count and audit bitstreams with known shares of ones and known overlaps."""

from __future__ import annotations

import json
import numpy as np
import unittest
from sc_neurocore.stochastic_doctor.diagnostics import (
    AuditSeverity,
    StochasticDoctor,
)


class TestStochasticDoctor(unittest.TestCase):
    """Full doctor audit tests."""

    def setUp(self) -> None:
        """Create a doctor with correlation and critical thresholds."""
        self.doc = StochasticDoctor(
            correlation_threshold=0.3,
            critical_threshold=0.7,
        )

    def test_compute_correlation(self) -> None:
        """Independent streams correlate near zero and a stream with itself near one."""
        rng = np.random.default_rng(42)
        a = rng.integers(0, 2, size=10000, dtype=np.uint8)
        b = rng.integers(0, 2, size=10000, dtype=np.uint8)
        scc = self.doc.compute_correlation(a, b)
        self.assertLess(abs(scc), 0.1)
        scc_same = self.doc.compute_correlation(a, a)
        self.assertGreater(scc_same, 0.9)

    def test_estimate_precision(self) -> None:
        """A half-ones stream estimates one half with its binomial variance."""
        bs = np.zeros(1000, dtype=np.uint8)
        bs[:500] = 1
        p, var = self.doc.estimate_precision(bs)
        self.assertAlmostEqual(p, 0.5, places=2)
        self.assertGreater(var, 0.0)
        # Theoretical: 0.5*0.5/1000 = 0.00025
        self.assertAlmostEqual(var, 0.00025, places=4)

    def test_compute_histogram(self) -> None:
        """An all-ones stream fills only the top bin of the word histogram."""
        bs = np.ones(128, dtype=np.uint8)
        hist = self.doc.compute_histogram(bs, word_size=64)
        self.assertEqual(len(hist), 65)
        self.assertEqual(hist[64], 2)
        self.assertEqual(hist[:64].sum(), 0)

    def test_histogram_of_a_word_longer_than_the_stream(self) -> None:
        """The whole stream is one word and the bins it cannot reach stay zero."""
        bs = np.array([1, 0, 1], dtype=np.uint8)
        self.assertEqual(
            self.doc.compute_histogram(bs, word_size=6).tolist(), [0, 0, 1, 0, 0, 0, 0]
        )
        self.assertEqual(self.doc.compute_histogram(bs[:0], word_size=2).tolist(), [0, 0, 0])

    def test_histogram_refuses_a_word_whose_bins_do_not_fit(self) -> None:
        """An impossible result size raises and leaves the process running."""
        bs = np.ones(5, dtype=np.uint8)
        with self.assertRaises(MemoryError):
            self.doc.compute_histogram(bs, word_size=2**44)
        for word_size in (2**60, 2**64):
            with self.subTest(word_size=word_size), self.assertRaises(ValueError):
                self.doc.compute_histogram(bs, word_size=word_size)

    def test_audit_layer_critical_correlation(self) -> None:
        """A layer with two identical neurons is audited as critical with hot neurons."""
        a = np.zeros(1024, dtype=np.uint8)
        a[:512] = 1
        b = a.copy()
        c = np.random.default_rng(42).integers(0, 2, size=1024, dtype=np.uint8)
        report = self.doc.audit_layer("test_layer", np.stack([a, b, c]))
        self.assertEqual(report.layer, "test_layer")
        self.assertEqual(report.num_neurons, 3)
        self.assertEqual(report.stream_length, 1024)
        self.assertGreater(report.max_correlation, 0.9)
        self.assertEqual(report.status, AuditSeverity.CRITICAL)
        self.assertGreater(len(report.hot_neurons), 0)

    def test_a_correlation_between_the_thresholds_is_a_warning(self) -> None:
        """Two streams with an SCC of one half give one warning with their pair and value."""
        a = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.uint8)
        b = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=np.uint8)
        report = self.doc.audit_layer("warned", np.stack([a, b]))
        self.assertEqual(report.status, AuditSeverity.WARNING)
        (finding,) = report.findings
        self.assertEqual(
            (finding.category, finding.severity, finding.neuron_pair),
            ("high_correlation", AuditSeverity.WARNING, (0, 1)),
        )
        self.assertAlmostEqual(finding.metric, 0.5, places=12)

    def test_audit_layer_ok(self) -> None:
        """A layer of independent random neurons is audited as OK."""
        rng = np.random.default_rng(42)
        streams = rng.integers(0, 2, size=(3, 1024), dtype=np.uint8)
        report = self.doc.audit_layer("ok_layer", streams)
        self.assertEqual(report.status, AuditSeverity.OK)

    def test_report_json_serialization(self) -> None:
        """The audit report serialises to JSON with its layer, status and findings."""
        a = np.zeros(128, dtype=np.uint8)
        a[:64] = 1
        report = self.doc.audit_layer("json_test", np.stack([a, a]))
        json_str = report.to_json()
        parsed = json.loads(json_str)
        self.assertEqual(parsed["layer"], "json_test")
        self.assertIn("status", parsed)
        self.assertIn("findings", parsed)

    def test_report_to_dict(self) -> None:
        """The audit report converts to a dictionary with its layer."""
        a = np.zeros(64, dtype=np.uint8)
        a[:32] = 1
        report = self.doc.audit_layer("dict_test", np.stack([a, a]))
        d = report.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(d["layer"], "dict_test")

    def test_precision_in_report(self) -> None:
        """Random streams give a mean precision near one half."""
        rng = np.random.default_rng(42)
        streams = rng.integers(0, 2, size=(4, 2048), dtype=np.uint8)
        report = self.doc.audit_layer("prec_test", streams)
        self.assertGreater(report.mean_precision, 0.3)
        self.assertLess(report.mean_precision, 0.7)
