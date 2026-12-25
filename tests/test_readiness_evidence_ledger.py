# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Generated readiness ledger freshness and committed receipt custody

"""The tracked readiness ledger and the committed receipts mirror the live verifier."""

from __future__ import annotations

from collections import Counter
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from defusedxml import ElementTree

from sc_neurocore.neurons.facet_receipts import (
    FACETS,
    FACET_RECEIPT_SCHEMA,
    INVALIDATION_MATRIX,
    RECEIPT_DIR,
    credit_problems,
    iter_receipts,
    latest_receipts,
    receipt_filename,
)
from sc_neurocore.neurons.model_identity import identity_registry
from sc_neurocore.neurons.receipt_execution import junit_checks
from sc_neurocore.neurons.readiness import (
    FACET_STATUSES,
    readiness_report,
    summarise,
    verify_receipt,
    verify_model,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_tool() -> ModuleType:
    tool_path = _repo_root() / "tools" / "readiness_evidence_ledger.py"
    spec = importlib.util.spec_from_file_location("readiness_evidence_ledger", tool_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _ledger() -> dict[str, Any]:
    path = _repo_root() / "docs/_generated/readiness_evidence_ledger.json"
    return dict(json.loads(path.read_text(encoding="utf-8")))


def test_tracked_ledger_is_current() -> None:
    """The generated ledger equals a fresh render of the live verifier."""
    tool = _load_tool()
    assert tool.ledger_problems(_repo_root()) == []


COSIM_PROFILES = {
    "AdaptiveThresholdIFNeuron": "adaptive_threshold_if",
    "AmariNeuralField": "amari_field",
    "BrunelWangNeuron": "brunel_wang",
    "LapicqueNeuron": "lapicque",
    "ResonateAndFireNeuron": "resonate_fire",
}


def test_recorded_cosim_profiles_keep_their_verified_labels() -> None:
    """The five established co-simulation profiles retain fresh executable receipts."""
    lost = {
        name: record.facet("cosim").to_public_dict()
        for name, profile in COSIM_PROFILES.items()
        if (record := verify_model(name, profile=profile)).facet("cosim").status != "bound"
    }
    assert not lost, f"co-simulation receipts lost their current source binding: {lost}"


def test_native_cosim_receipts_cover_both_lowering_modes() -> None:
    """Require the executed native cases and their recorded fixed-point formats."""
    receipts = latest_receipts(RECEIPT_DIR)
    # The module names below are those recorded by the native RTL emitters.
    cases = {
        "AdaptiveThresholdIFNeuron": (
            "sc_adaptive_threshold_if_q3232",
            32,
            "adaptive_threshold_trajectory",
        ),
        "AmariNeuralField": ("amari", 16, "amari_scalar_field"),
        "BrunelWangNeuron": ("sc_brunel_wang", 16, "brunel_wang_state_dependent_denominator"),
        "LapicqueNeuron": ("lapicque_native", 32, "lapicque_composite_denominators"),
        "ResonateAndFireNeuron": (
            "sc_resonate_and_fire_q3232",
            32,
            "resonate_and_fire_composite_denominator",
        ),
    }
    for name, profile in COSIM_PROFILES.items():
        module, fraction, validator = cases[name]
        _, receipt = receipts[name, "cosim", profile]
        xml = receipt.validator["junit_xml"]
        counts, nodes = junit_checks(xml)
        assert counts["passed"] == counts["collected"], profile
        formats = Counter(
            prop.get("value")
            for prop in ElementTree.fromstring(xml, forbid_dtd=True).iter("property")
            if prop.get("name") == f"equation.{module}"
        )
        inputs = ("-0.5-", "0.5-") if profile == "amari_field" else ("",)
        for mode in ("lut-v1", "v2"):
            label = f"Q{fraction}.{fraction} ({2 * fraction}-bit signed), function_lowering={mode}"
            assert formats[label] >= len(inputs), (profile, label, formats)
            for prefix in inputs:
                case = f".test_native_{validator}[{prefix}{mode}]"
                assert any(node.endswith(case) for node in nodes), (profile, case)


def test_ledger_payload_mirrors_the_verifier() -> None:
    """Every model, facet definition and summary in the ledger is the live one."""
    payload = _ledger()
    assert payload["schema"] == "sc-neurocore.readiness-evidence-ledger.v1"
    assert set(payload["status_definition"]) == set(FACET_STATUSES)
    assert [facet["name"] for facet in payload["facets"]] == [spec.name for spec in FACETS]
    assert payload["invalidation_matrix"] == {
        name: list(kinds) for name, kinds in INVALIDATION_MATRIX.items()
    }
    records = readiness_report()
    assert payload["summary"] == summarise(records.values())
    models = {row["class_name"]: row for row in payload["models"]}
    expected = {
        name for name, identity in identity_registry().items() if identity.kind != "api-alias"
    }
    assert set(models) == expected
    for name, record in records.items():
        assert models[name] == record.to_public_dict()
    assert "timestamp" not in payload
    assert "head" not in payload


def test_committed_receipts_are_creditable_named_and_fresh() -> None:
    """Every receipt is sealed and correctly named; the newest per facet is still bound.

    Superseded receipts stay in the store as history and may be stale; only the
    newest receipt of each (class, facet) must match the current subjects.
    """
    receipts = list(iter_receipts(RECEIPT_DIR))
    assert receipts, "the receipt store must hold the representative receipts"
    for path, receipt in receipts:
        assert path.name == receipt_filename(
            receipt.class_name,
            receipt.facet,
            receipt.recorded_at,
            profile=receipt.profile if receipt.schema == FACET_RECEIPT_SCHEMA else "",
        )
        if receipt.schema != FACET_RECEIPT_SCHEMA:
            assert any("legacy receipt" in p for p in credit_problems(receipt))
            continue
        assert credit_problems(receipt, class_name=receipt.class_name) == ()
        assert receipt.runtime["git_head"]
        assert receipt.counts["passed"] >= 1
        assert receipt.counts["skipped"] == 0
    for path, receipt in latest_receipts(RECEIPT_DIR).values():
        status, changed, problems = verify_receipt(receipt, class_name=receipt.class_name)
        assert (status, changed, problems) == ("bound", (), ()), path.name


def test_summary_cli_prints_the_partition(capsys: pytest.CaptureFixture[str]) -> None:
    """The --summary mode prints the same partition the ledger carries."""
    tool = _load_tool()
    assert tool.main(["--summary"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == _ledger()["summary"]
