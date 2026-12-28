# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Adaptive precision proof receipts

"""Verify receipt provenance, numeric boundaries and repeated execution."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.compiler._sby_runner import run_sby_task
from sc_neurocore.compiler.adaptive_precision import write_precision_formal_evidence_bundle
from sc_neurocore.compiler.synapse_precision import SynapsePrecision
from tests.adaptive_precision_support import _needs_formal
from tests.resource_limits_support import file_size_limit
from tools.host_limits import time_limit


def _plan(bound: float, length: int = 4) -> SynapsePrecision:
    """Create a single synapse with an explicit error budget."""
    return SynapsePrecision(0, "dense", 0, 0, 8, length, 1.0, bound, 0.0, bound)


@_needs_formal
@pytest.mark.parametrize("induction", [False, True])
def test_executed_report_and_replay(tmp_path: Path, induction: bool) -> None:
    """Replay the published script and check every recorded input digest."""
    plan = _plan(7.75 / 65536)
    manifest = write_precision_formal_evidence_bundle(
        tmp_path, [plan], module_name="dut", execute=True, unbounded=induction
    )
    files = manifest["artifacts"]
    report = json.loads((tmp_path / files["report"]).read_bytes())
    assert report["formal_claim"] == manifest["formal_claim"]
    assert report["assignments"] == [plan.to_dict()]
    claim = manifest["formal_claim"]
    assert claim["proof_unbounded"] is induction
    assert claim["proof_returncode"] == 0
    assert claim["monitor"]["max_total_error_q16"] == 7
    assert claim["monitor"]["per_step_bound_q16"] == 1
    assert claim["monitor"]["zero_only"] is False
    assert claim["proof_scope"] == "conditional_error_monitor"
    for key, name in files.items():
        digest = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        assert digest == manifest["sha256"][key]
        if key != "report":
            assert digest == report["sha256"][key]
    result = run_sby_task(tmp_path, files["sby"], timeout_s=time_limit(60))
    assert (result.verdict, result.rc, result.returncode) == ("PASS", 0, 0)
    unrun = write_precision_formal_evidence_bundle(tmp_path, [plan], module_name="dut")
    assert not (tmp_path / files["report"]).exists()
    assert "report" not in unrun["sha256"]
    assert unrun["formal_claim"]["proof_unbounded"] is False


@_needs_formal
def test_zero_only_budget_is_explicit(tmp_path: Path) -> None:
    """A very small positive bound can permit only zero increments."""
    manifest = write_precision_formal_evidence_bundle(tmp_path, [_plan(3 / 65536)], execute=True)
    claim = manifest["formal_claim"]
    assert claim["formal_proof_passed"] is True
    assert claim["monitor"]["zero_only"] is True
    assert claim["monitor"]["per_step_bound_q16"] == 0


@pytest.mark.parametrize(
    "plan", [_plan(65536.0), _plan(1e300), _plan(0.5, 2**31), replace(_plan(0.5), bit_width=2**31)]
)
def test_unrepresentable_parameters_fail_before_writes(
    tmp_path: Path, plan: SynapsePrecision
) -> None:
    """The HDL parameter width must not silently truncate the plan."""
    with pytest.raises(ValueError, match="monitor"):
        write_precision_formal_evidence_bundle(tmp_path, [plan])
    assert not list(tmp_path.iterdir())


@_needs_formal
@pytest.mark.skipif(os.name != "posix", reason="Uses POSIX resource limits")
def test_error_invalidates_prior_success(tmp_path: Path) -> None:
    """A failed refresh must not leave an earlier successful receipt in place.

    After a real successful proof, the refresh runs under a soft file-size limit
    of twice its largest input. The real SymbiYosys run cannot write its work
    files and does not complete, and neither earlier receipt remains.
    """
    write_precision_formal_evidence_bundle(tmp_path, [_plan(0.1)], module_name="dut", execute=True)
    receipts = sorted(path.name for path in tmp_path.glob("dut_formal_*.json"))
    assert receipts == ["dut_formal_manifest.json", "dut_formal_report.json"]
    limit = 2 * max(path.stat().st_size for path in tmp_path.iterdir() if path.is_file())
    with file_size_limit(limit), pytest.raises(RuntimeError, match="did not complete"):
        write_precision_formal_evidence_bundle(
            tmp_path, [_plan(0.2)], module_name="dut", execute=True
        )
    assert not list(tmp_path.glob("dut_formal_*.json"))


def test_link_does_not_redirect_bundle(tmp_path: Path) -> None:
    """A sibling link must not turn a generated file into a write to another name."""
    sentinel = tmp_path / "data"
    sentinel.write_bytes(b"original")
    (tmp_path / "dut.v").symlink_to(sentinel)
    with pytest.raises(ValueError, match="artefact"):
        write_precision_formal_evidence_bundle(tmp_path, [_plan(0.1)], module_name="dut")
    assert sentinel.read_bytes() == b"original"


@_needs_formal
def test_unsigned_limit_and_negative_control(tmp_path: Path) -> None:
    """Exercise all 32 budget bits and catch one extra LSB in the actual datapath."""
    plan = _plan((2**32 - 1) / 65536, length=1)
    manifest = write_precision_formal_evidence_bundle(
        tmp_path, [plan], module_name="dut", execute=True
    )
    claim = manifest["formal_claim"]
    assert claim["formal_proof_passed"] is True
    assert claim["monitor"]["max_total_error_q16"] == 2**32 - 1
    rtl = tmp_path / "dut.v"
    original = rtl.read_text(encoding="utf-8")
    rtl.write_text(
        original.replace("err_acc + err_step;", "err_acc + err_step + 1'b1;"), encoding="utf-8"
    )
    result = run_sby_task(tmp_path, "dut.sby", timeout_s=time_limit(60))
    assert (result.verdict, result.rc, result.returncode) == ("FAIL", 2, 2)


@_needs_formal
@pytest.mark.skipif(os.name != "posix", reason="Uses a POSIX launcher")
def test_changed_subject_invalidates_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all solver inputs and refuse to publish after a concurrent change.

    Exception to the real-test rule (CEO_DIRECTIVES section 8), stated here and in
    the review record: the change is real, made by another process to the proof's
    own script, but no test can time a concurrent writer against the solver. The
    launcher checks that the solver received the written inputs, runs the real
    SymbiYosys and only then appends to the script. Real proofs with intact inputs
    are in ``test_executed_report_and_replay``.
    """
    import shutil

    real_sby = shutil.which("sby")
    assert real_sby is not None
    launcher = tmp_path / "sby"
    launcher.write_text(
        '#!/bin/sh\nset -e\nfor f in dut.v dut_sva.sv dut.sby; do cmp "$f" "$OUT/$f"; done\n'
        '"$REAL_SBY" "$@"\necho "// changed" >> "$OUT/dut.sby"\n',
        encoding="utf-8",
    )
    launcher.chmod(0o700)
    monkeypatch.setenv("REAL_SBY", real_sby)
    monkeypatch.setenv("OUT", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    with pytest.raises(RuntimeError, match="changed during proof"):
        write_precision_formal_evidence_bundle(
            tmp_path, [_plan(0.25)], module_name="dut", execute=True
        )
    assert not list(tmp_path.glob("dut_formal_*.json"))
