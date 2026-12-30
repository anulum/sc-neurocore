# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The physical-GPU evidence record behind the coverage platform exception

"""Hold the evidence recorder to the three reports of a physical-GPU run and its refusals.

The Windows fixture contains the adapter, passing JUnit case and coverage entry
from a physical GTX 1060 run on Vulkan. Only the registered file is retained.
The tests copy the repository's register and GPU sources before running the
recorder so that the committed record cannot be overwritten.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import tools.coverage_exception_gate as gate
import tools.gpu_waveform_encoder_evidence as evidence

#: The JUnit report of a passing run of the GPU test, after a same-named test of another module.
PASSED = (
    '<testsuites><testsuite name="pytest"><testcase classname="tests.other" '
    'name="test_installed_gpu_encoder_uses_the_reported_physical_backend"><failure/></testcase>'
    "<testcase "
    'classname="tests.test_waveform_stream" '
    'name="test_installed_gpu_encoder_uses_the_reported_physical_backend" time="0.4"/>'
    "</testsuite></testsuites>"
)


def _checkout(root: Path) -> None:
    """Copy the registered sources byte for byte, leaving space for a new record."""
    register, _ = gate.load_register(gate.ROOT)
    for path in [gate.REGISTER, *register["source_set"]]:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(gate.ROOT / path, root / path)


def _inputs(
    root: Path,
    *,
    adapter: dict[str, Any] | None = None,
    junit: str | None = None,
    executed: list[int] | None = None,
) -> list[str]:
    """Write the three reports of a run and return the recorder's command line for them.

    Parameters
    ----------
    root : Path
        The checkout.
    adapter : dict[str, Any] | None, default=None
        The adapter JSON; a physical Vulkan adapter when None.
    junit : str | None, default=None
        The JUnit report or the captured test case.
    executed : list[int] | None, default=None
        The executed lines of the excepted file; the registered line when None.

    Returns
    -------
    list[str]
        The arguments for :func:`tools.gpu_waveform_encoder_evidence.main`.
    """
    capture = json.loads((gate.ROOT / "tests/fixtures/waveform_gpu_windows.json").read_bytes())
    coverage = capture["coverage"]
    if executed is not None:
        (measured,) = coverage["files"].values()
        measured["executed_lines"] = executed
    (root / "adapter.json").write_text(
        json.dumps(capture["adapter"] if adapter is None else adapter), encoding="utf-8"
    )
    (root / "junit.xml").write_text(capture["junit"] if junit is None else junit, encoding="utf-8")
    (root / "coverage.json").write_text(json.dumps(coverage), encoding="utf-8")
    return [
        "--adapter",
        str(root / "adapter.json"),
        "--junit",
        str(root / "junit.xml"),
        "--coverage-json",
        str(root / "coverage.json"),
        "--python-version",
        capture["python"],
        "--root",
        str(root),
    ]


@pytest.mark.parametrize("windows", [True, False], ids=["windows", "posix"])
def test_a_passing_physical_gpu_run_is_recorded_with_its_source_digests(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], windows: bool
) -> None:
    """The record names the adapter, the passing test, the covered line and each source's digest.

    Parameters
    ----------
    tmp_path : Path
        The checkout.
    capsys : pytest.CaptureFixture[str]
        Captures the confirmation.
    windows : bool
        Use the captured paths or replay the run with POSIX separators.
    """
    _checkout(tmp_path)
    arguments = _inputs(tmp_path, junit=None if windows else PASSED)
    register, entries = gate.load_register(tmp_path)
    report = tmp_path / "coverage.json"
    if not windows:
        data = json.loads(report.read_bytes())
        data["files"] = {k.replace("\\", "/"): v for k, v in data["files"].items()}
        report.write_text(json.dumps(data), encoding="utf-8")
    before = report.read_bytes()
    assert evidence.main(arguments) == 0
    assert report.read_bytes() == before
    assert "recorded NVIDIA GeForce GTX 1060" in capsys.readouterr().out
    record = json.loads(
        (tmp_path / "tools/gpu_waveform_encoder_evidence.json").read_text(encoding="utf-8")
    )
    assert record["schema"] == gate.EVIDENCE_SCHEMA
    assert record["decisions"] == register["decisions"]
    assert record["adapter"] == {"name": "NVIDIA GeForce GTX 1060", "api": "Vulkan"}
    assert record["test"] == {"nodeid": evidence.GPU_TEST, "outcome": "passed"}
    assert record["excepted_lines_covered"] == [
        {"path": entry.path, "line": entry.line} for entry in entries
    ]
    assert record["source_sha256"] == {
        name: hashlib.sha256((gate.ROOT / name).read_bytes()).hexdigest()
        for name in register["source_set"]
    }
    assert record["tool_versions"] == {
        "python": "3.14.10",
        "sc_neurocore_engine": "5.0.0",
        "coverage": "7.18.1",
    }
    assert record["recorded_at"].endswith("Z")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"adapter": {"name": "llvmpipe", "api": "Gl"}},
            "is not a physical adapter's graphics API",
        ),
        ({"adapter": {"name": "", "api": "Vulkan"}}, "is not a physical adapter's graphics API"),
        (
            {"adapter": {"name": "llvmpipe (LLVM 20.1.2, 256 bits)", "api": "Vulkan"}},
            "is a known software adapter (llvmpipe)",
        ),
        (
            {"adapter": {"name": "Google SwiftShader Device", "api": "Vulkan"}},
            "is a known software adapter (swiftshader)",
        ),
        (
            {"adapter": {"name": "Microsoft Basic Render Driver", "api": "Dx12"}},
            "is a known software adapter (microsoft basic render)",
        ),
        (
            {"junit": PASSED.replace('time="0.4"/>', 'time="0.4"><skipped/></testcase>')},
            "skipped; the evidence needs it",
        ),
        (
            {"junit": PASSED.replace('time="0.4"/>', 'time="0.4"><failure/></testcase>')},
            "failed; the evidence needs it",
        ),
        (
            {"junit": PASSED.replace('time="0.4"/>', 'time="0.4"><error/></testcase>')},
            "failed; the evidence needs it",
        ),
        ({"junit": "<testsuites/>"}, "has no result for"),
        ({"junit": "<testsuites"}, "cannot be parsed"),
        ({"executed": [1, 2]}, "_waveform_gpu.py:46 did not run on the GPU"),
    ],
)
def test_a_run_that_does_not_prove_the_line_on_a_physical_gpu_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], overrides: dict[str, Any], message: str
) -> None:
    """No record is written unless a physical adapter passed the test and ran the line.

    Parameters
    ----------
    tmp_path : Path
        The checkout.
    capsys : pytest.CaptureFixture[str]
        Captures the refusal.
    overrides : dict[str, Any]
        The reports to replace.
    message : str
        The refusal the recorder must print.
    """
    _checkout(tmp_path)
    assert evidence.main(_inputs(tmp_path, **overrides)) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "tools/gpu_waveform_encoder_evidence.json").exists()


def test_a_missing_gpu_source_or_register_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A source the register names must exist, and the register itself must be readable.

    Parameters
    ----------
    tmp_path : Path
        The checkout.
    capsys : pytest.CaptureFixture[str]
        Captures the refusals.
    """
    _checkout(tmp_path)
    arguments = _inputs(tmp_path)
    source = "engine/src/waveform_stream_gpu.rs"
    (tmp_path / source).unlink()
    assert evidence.main(arguments) == 2
    assert f"{source} of the GPU sources cannot be read" in capsys.readouterr().err
    (tmp_path / gate.REGISTER).write_text('{"schema": "other.v1"}', encoding="utf-8")
    assert evidence.main(arguments) == 2
    assert "register declares 'other.v1'" in capsys.readouterr().err
    with pytest.raises(evidence.EvidenceError, match="register declares"):
        evidence.build_record(tmp_path, {}, PASSED, {}, "3.14.10", "2026-11-22T00:00:00Z")


def test_this_repository_record_is_a_physical_gpu_run_of_the_registered_line() -> None:
    """The committed record ran the GPU test on a physical adapter and covered the excepted line."""
    register, entries = gate.load_register(gate.ROOT)
    record = json.loads((gate.ROOT / register["evidence"]).read_text(encoding="utf-8"))
    assert record["test"]["outcome"] == "passed"
    assert record["adapter"]["api"] in evidence.PHYSICAL_APIS
    assert record["excepted_lines_covered"] == [
        {"path": entry.path, "line": entry.line} for entry in entries
    ]
    assert sorted(record["source_sha256"]) == sorted(register["source_set"])


def test_the_recorder_runs_as_a_script(tmp_path: Path) -> None:
    """``python tools/gpu_waveform_encoder_evidence.py`` exits 2 for a refused run.

    Parameters
    ----------
    tmp_path : Path
        The checkout.
    """
    _checkout(tmp_path)
    arguments = _inputs(tmp_path, adapter={"name": "llvmpipe", "api": "Gl"})
    done = subprocess.run(
        [sys.executable, str(gate.ROOT / "tools/gpu_waveform_encoder_evidence.py"), *arguments],
        capture_output=True,
        text=True,
        check=False,
        cwd=gate.ROOT,
    )
    assert done.returncode == 2
    assert "is not a physical adapter's graphics API" in done.stderr


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("alias", "ambiguous coverage path"),
        ("missing", "no measured files"),
        ("parent", "did not run on the GPU"),
        ("case", "did not run on the GPU"),
        ("prefix", "did not run on the GPU"),
        ("absolute", "did not run on the GPU"),
    ],
)
def test_an_unmatched_or_ambiguous_report_preserves_the_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], change: str, reason: str
) -> None:
    """A passing test in a different source tree cannot replace the physical evidence.

    Parameters
    ----------
    tmp_path : Path
        Copy of the registered files.
    capsys : pytest.CaptureFixture[str]
        Captures the input error.
    change : str
        Ambiguity or mismatch introduced into the captured report.
    reason : str
        Diagnostic that identifies the problem.
    """
    _checkout(tmp_path)
    arguments = _inputs(tmp_path)
    register, _ = gate.load_register(tmp_path)
    record = tmp_path / register["evidence"]
    original = (gate.ROOT / register["evidence"]).read_bytes()
    record.write_bytes(original)
    report = tmp_path / "coverage.json"
    data = json.loads(report.read_bytes())
    ((native, row),) = data["files"].items()
    slash = native.replace("\\", "/")
    data["files"] = {
        "alias": {native: row, slash: row},
        "missing": {},
        "parent": {"src\\..\\" + native: row},
        "case": {native.upper(): row},
        "prefix": {"other\\" + native: row},
        "absolute": {"C:\\" + native: row},
    }[change]
    report.write_text(json.dumps(data), encoding="utf-8")
    assert evidence.main(arguments) == 2
    assert reason in capsys.readouterr().err
    assert record.read_bytes() == original
