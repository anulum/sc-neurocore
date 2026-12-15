# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio endpoints cache

"""Focused suite: TestCacheStats from former test_studio_endpoints.py."""

from __future__ import annotations

from typing import Any

from sc_neurocore.studio.evidence_receipt import (
    EVIDENCE_RECEIPT_KEY,
    read_evidence_receipt,
    subject_of,
)
from sc_neurocore.studio.evidence_seal import seal_sha256
from tests.studio_endpoints_support import TestClient
from tests.studio_endpoints_support import client as client


class TestCacheStats:
    """Verify public cache counters and simulation result reuse."""

    def test_cache_stats(self, client: TestClient) -> None:
        """Expose hit, miss and size counters through the running Studio API."""
        r = client.get("/api/cache/stats")
        assert r.status_code == 200
        data = r.json()
        assert "hits" in data
        assert "misses" in data
        assert "size" in data

    def test_simulation_cache_reuses_and_evicts_results(self, client: TestClient) -> None:
        """Retain a recently reused run when the cache must evict an older one."""
        payload = {
            "dt": 0.1,
            "duration": 1.0,
            "equations": ["dv/dt = I"],
            "init": {"v": 0.0},
        }

        def simulate(index: int) -> dict[str, Any]:
            """Run a distinct current through the actual equation endpoint."""
            response = client.post("/api/simulate", json={**payload, "current": 300.25 + index})
            assert response.status_code == 200, response.text
            result: dict[str, Any] = response.json()
            return result

        before = client.get("/api/cache/stats").json()
        runs = [simulate(index) for index in range(64)]
        first_body = runs[0]
        first_key = first_body["experiment"]["experiment_sha256"]
        second_key = runs[1]["experiment"]["experiment_sha256"]
        assert first_key != second_key
        cached_body = simulate(0)
        assert simulate(64)["cache"]["hit"] is False
        assert simulate(0)["cache"] == {"hit": True, "key": first_key}
        assert simulate(1)["cache"] == {"hit": False, "key": second_key}
        # A cached response is the first one, apart from the cache report that
        # says where it came from — which is the one field that must differ —
        # and the receipt, which seals the response it accompanies and so
        # differs with it. Both receipts name the same run.
        assert first_body["cache"] == {"hit": False, "key": first_key}
        assert cached_body["cache"] == {"hit": True, "key": first_key}
        assert {
            k: v for k, v in cached_body.items() if k not in ("cache", EVIDENCE_RECEIPT_KEY)
        } == {k: v for k, v in first_body.items() if k not in ("cache", EVIDENCE_RECEIPT_KEY)}
        first_receipt = read_evidence_receipt(first_body)
        cached_receipt = read_evidence_receipt(cached_body)
        assert first_receipt is not None and cached_receipt is not None
        assert first_receipt.scope == cached_receipt.scope
        assert first_receipt.seal_sha256 != cached_receipt.seal_sha256
        assert cached_receipt.seal_sha256 == seal_sha256(subject_of(cached_body))
        after = client.get("/api/cache/stats").json()
        assert after["hits"] - before["hits"] == 2
        assert after["misses"] - before["misses"] == 66
        assert after["size"] == 64
