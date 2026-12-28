# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — resource-check command exit statuses

"""The ``resource-check`` command maps each overall verdict to its exit status."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.cli.parser import main
from tests.engine_requirement import require_engine
from tests.test_ir_sv_target_report import _dense
from tests.test_studio_resource_feedback import real_flow
from tools.host_limits import time_limit

require_engine()


@pytest.fixture
def graph_file(tmp_path: Path) -> Path:
    """Write a valid 2x2 dense graph as IR text."""
    path = tmp_path / "dense.sc.graph"
    path.write_text(_dense(2, 2).to_text(), encoding="utf-8")
    return path


def test_unreadable_or_unparsable_graphs_and_a_zero_clock_are_undetermined(
    graph_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Input the command cannot judge exits 2 with a message, before any tool runs."""
    assert (
        main(
            [
                "resource-check",
                str(tmp_path / "missing.sc.graph"),
                "--clock-mhz",
                "12",
                "--timeout-seconds",
                str(time_limit(900)),
            ]
        )
        == 2
    )
    assert "cannot read IR graph" in capsys.readouterr().out
    garbage = tmp_path / "garbage.sc.graph"
    garbage.write_text("this is not IR\n", encoding="utf-8")
    assert (
        main(
            [
                "resource-check",
                str(garbage),
                "--clock-mhz",
                "12",
                "--timeout-seconds",
                str(time_limit(900)),
            ]
        )
        == 2
    )
    assert "cannot read IR graph" in capsys.readouterr().out
    assert (
        main(
            [
                "resource-check",
                str(graph_file),
                "--clock-mhz",
                "0",
                "--timeout-seconds",
                str(time_limit(900)),
            ]
        )
        == 2
    )
    assert "--clock-mhz and --timeout-seconds must be positive" in capsys.readouterr().out
    for timeout in ("0", "inf", "nan"):
        invalid_timeout = [
            "resource-check",
            str(graph_file),
            "--clock-mhz",
            "12",
            "--timeout-seconds",
            timeout,
        ]
        assert main(invalid_timeout) == 2
        assert "--clock-mhz and --timeout-seconds must be positive" in capsys.readouterr().out


def test_a_graph_that_fails_verification_exits_undetermined(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A parsed graph with verification problems is listed and exits 2."""
    from tests.test_evidence_packet import _DCLS

    failing = tmp_path / "failing.sc.graph"
    failing.write_text(
        _DCLS.replace("bitstream<7>", "bool").replace("offsets=[6]", "offsets=[0;1]"),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "resource-check",
                str(failing),
                "--clock-mhz",
                "12",
                "--timeout-seconds",
                str(time_limit(900)),
            ]
        )
        == 2
    )
    out = capsys.readouterr().out
    assert "fails IR verification:" in out and out.count("\n  ") >= 1


@pytest.mark.parametrize(
    "target",
    ["ice40", "ecp5", "zynq7:xc7z020clg400-1", "zynq-ultrascale-plus:ZU3EG"],
)
def test_missing_tools_exit_undetermined(target: str, graph_file: Path, tmp_path: Path) -> None:
    """A real CLI process whose PATH holds no tool exits 2 with an undetermined toolchain."""
    empty = tmp_path / "empty"
    empty.mkdir()
    output = tmp_path / "missing-tools.json"
    environment = {
        **os.environ,
        "PATH": str(empty),
        "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "sc_neurocore.cli",
            "resource-check",
            str(graph_file),
            "--target",
            target,
            "--clock-mhz",
            "12",
            "--timeout-seconds",
            str(time_limit(600)),
            "-o",
            str(output),
        ],
        capture_output=True,
        check=False,
        env=environment,
        text=True,
        timeout=time_limit(600),
    )
    assert completed.returncode == 2, completed.stderr
    report = json.loads(output.read_bytes())
    assert report["verdict"] == "undetermined"
    assert report["checks"][0]["name"] == "toolchain"
    assert completed.stdout.splitlines()[: len(_printed(report))] == _printed(report)


def test_a_check_without_an_output_file_is_printed_only(
    graph_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without ``-o`` the verdict is printed and no file is written."""
    empty = tmp_path / "no-tools"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    before = sorted(tmp_path.rglob("*"))
    arguments = ["resource-check", str(graph_file), "--clock-mhz", "12"]
    with contextlib.chdir(empty):
        assert main([*arguments, "--timeout-seconds", str(time_limit(900))]) == 2
    assert capsys.readouterr().out.splitlines()[-1] == "verdict: undetermined"
    assert sorted(tmp_path.rglob("*")) == before


def test_an_unsupported_target_is_refused() -> None:
    """An unsupported target is an argument error, not a silent fallback."""
    with pytest.raises(SystemExit) as raised:
        main(
            [
                "resource-check",
                "g.sc.graph",
                "--clock-mhz",
                "12",
                "--timeout-seconds",
                str(time_limit(900)),
                "--target",
                "gowin",
            ]
        )
    assert raised.value.code == 2


def _printed(report: dict[str, Any]) -> list[str]:
    """Return the lines that name every check of a report and then its verdict."""
    lines = [f"{row['verdict']:>12}  {row['name']}: {row['detail']}" for row in report["checks"]]
    if "estimate_comparison" in report:
        lines.append(f"estimate: {report['estimate_comparison']}")
    return [*lines, f"verdict: {report['verdict']}"]


@real_flow
@pytest.mark.parametrize(
    ("clock", "status", "verdict"), [("12", 0, "pass"), ("100", 1, "violation")]
)
def test_the_verdict_of_a_real_run_is_printed_written_and_the_exit_status(
    clock: str,
    status: int,
    verdict: str,
    graph_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The routed 2x2 dense layer holds 12 MHz and misses 100 MHz."""
    output = tmp_path / "report.json"
    arguments = ["resource-check", str(graph_file), "--clock-mhz", clock]
    actual = main([*arguments, "--timeout-seconds", str(time_limit(900)), "-o", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert (actual, report["verdict"]) == (status, verdict), report["checks"]
    timing = next(check for check in report["checks"] if check["name"] == "timing")
    assert timing["verdict"] == verdict
    assert capsys.readouterr().out.splitlines()[: len(_printed(report))] == _printed(report)


def _check_target(
    source: Path, output: Path, target: str, *, clock: int
) -> tuple[int, dict[str, Any]]:
    status = main(
        [
            "resource-check",
            str(source),
            "--target",
            target,
            "--clock-mhz",
            str(clock),
            "--timeout-seconds",
            str(time_limit(900)),
            "-o",
            str(output),
        ]
    )
    return status, json.loads(output.read_bytes())


@pytest.mark.parametrize(("clock", "status"), [(12, 0), (100, 1)])
def test_ecp5_build_gate_checks_routed_timing(tmp_path: Path, clock: int, status: int) -> None:
    """Use real nextpnr-ECP5 to accept and reject clock budgets on a composed graph."""
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    source = tmp_path / "composed-dense.sc"
    source.write_text(_COMPOSED_DENSE, encoding="utf-8")
    actual, report = _check_target(source, tmp_path / "ecp5.json", "ecp5", clock=clock)
    if not shutil.which("yosys") or not shutil.which("nextpnr-ecp5"):
        assert actual == 2 and report["verdict"] == "undetermined"
        assert report["checks"][0]["name"] == "toolchain"
        return
    assert actual == status, report["checks"]
    checks = {check["name"]: check["verdict"] for check in report["checks"]}
    assert checks["logic_fits_device"] == "pass"
    assert checks["timing"] == ("pass" if status == 0 else "violation")
    assert report["place_and_route"]["success"]
    assert "io_fits_package" not in checks


@pytest.mark.parametrize(
    ("target", "clock", "status"),
    [
        ("zynq7:xc7z020clg400-1", 100, 1),
        ("zynq-ultrascale-plus:ZU3EG", 12, 0),
    ],
)
def test_zynq_build_gate_uses_vivado_setup_slack(
    tmp_path: Path, target: str, clock: int, status: int
) -> None:
    """Judge actual Vivado timing on each supported Zynq family."""
    from tests.test_ir_equivalence import _COMPOSED_DENSE

    source = tmp_path / "composed-dense.sc"
    source.write_text(_COMPOSED_DENSE, encoding="utf-8")
    actual, report = _check_target(source, tmp_path / "zynq.json", target, clock=clock)
    if not shutil.which("vivado"):
        assert actual == 2 and report["verdict"] == "undetermined"
        assert report["checks"][0]["name"] == "toolchain"
        return
    assert actual == status, report["checks"]
    assert report["place_and_route"]["timing_met"] is (status == 0)
    assert report["synthesis"]["status"] == "completed"
    assert len(report["synthesis"]["report_sha256"]) == 64
    assert "report" not in report["synthesis"]
