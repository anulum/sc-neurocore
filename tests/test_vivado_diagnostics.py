# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Vivado failure reports from the Zynq synthesis recording

"""Check which Vivado log bytes survive in a failed resource check."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

import pytest

from sc_neurocore.safety_cert._vivado_diagnostics import vivado_log_excerpt
from sc_neurocore.safety_cert._vivado_runner import run_hdl_batch
from tools.host_limits import time_limit

CAPTURE = Path(__file__).parent / "fixtures/vivado_route/zynq7_unknown_top/vivado_log_tail.txt"


def test_real_synthesis_failure_keeps_both_errors_stage_and_final_line() -> None:
    """The summary at the end of the log used to displace the missing module."""
    lines = CAPTURE.read_text(encoding="utf-8").splitlines()
    excerpt = vivado_log_excerpt(CAPTURE)
    assert excerpt.splitlines()[:3] == [
        "ERROR: [Synth 8-439] module 'no_such_top' not found",
        "ERROR: [Common 17-69] Command failed: Vivado Synthesis failed",
        "synth_design failed",
    ]
    assert excerpt.splitlines()[-1] == lines[-1]
    assert excerpt.count("ERROR:") == 2
    assert excerpt.count("synth_design failed") == 1
    assert len(excerpt.encode()) <= 600


def test_repeated_errors_and_late_output_keep_the_first_cause(tmp_path: Path) -> None:
    """Preserve the first cause and the failing stage after a long postamble.

    Parameters
    ----------
    tmp_path : Path
        Directory for the extended log.
    """
    log = tmp_path / "vivado.log"
    capture = CAPTURE.read_bytes()
    first, *_, last = capture.splitlines()
    log.write_bytes((b"  " + first + b"\r\n") * 20 + capture + (last + b"\n") * 20)
    excerpt = vivado_log_excerpt(log).encode()
    assert excerpt.startswith(first + b"\n")
    assert excerpt.count(first) == 1 and excerpt.count(b"ERROR:") == 2
    assert excerpt.count(b"synth_design failed") == 1
    assert excerpt.endswith(last) and len(excerpt) <= 600


def test_only_an_error_at_the_start_of_a_line_takes_priority(tmp_path: Path) -> None:
    """A chunk boundary in a long line cannot turn quoted output into an error.

    Parameters
    ----------
    tmp_path : Path
        Directory for the long line and a truncated output stream.
    """
    log = tmp_path / "vivado.log"
    log.touch()
    assert vivado_log_excerpt(log) == ""
    first = CAPTURE.read_bytes().splitlines()[0]
    data = b"x" * 600 + first + b"\n" + b"y" * 601 + b"\xff"
    log.write_bytes(data)
    assert vivado_log_excerpt(log) == "y" * 599 + "\ufffd"


def test_complete_short_lines_and_an_oversized_error(tmp_path: Path) -> None:
    """Keep context in order and cap even a single unterminated error.

    Parameters
    ----------
    tmp_path : Path
        Directory for excerpts at the length boundary.
    """
    log = tmp_path / "vivado.log"
    first, *_, last = CAPTURE.read_bytes().splitlines()
    log.write_bytes(last + b"\r\n" + first)
    assert vivado_log_excerpt(log).encode() == first + b"\n" + last
    log.write_bytes(first + b"\n" + last * 20)
    assert vivado_log_excerpt(log).encode() == first
    log.write_bytes(first * 20)
    assert vivado_log_excerpt(log).encode() == (first * 20)[:600]


def test_batch_elaborates_the_recorded_rtl_and_names_a_missing_top() -> None:
    """Use Icarus to elaborate the same RTL with its real top and a missing one."""
    tool = shutil.which("iverilog")
    assert tool is not None
    inputs = {"target.sv": CAPTURE.with_name("target.sv").read_bytes()}
    reports = ("dense.vvp", "iverilog.log")
    arguments = ("-g2012", "-o", "dense.vvp", "-s")
    success = run_hdl_batch(
        tool, inputs, (*arguments, "composed_dense", "target.sv"), reports, time_limit(120)
    )
    assert success is not None and success[0] is None
    assert success[1]["dense.vvp"]
    failed = run_hdl_batch(
        tool, inputs, (*arguments, "no_such_top", "target.sv"), reports, time_limit(120)
    )
    assert failed is not None
    diagnosis, written = failed
    assert diagnosis is not None and "no_such_top" in diagnosis
    assert written.keys() == {"iverilog.log"} and b"no_such_top" in written["iverilog.log"]


def test_batch_loses_the_executable_after_lookup(tmp_path: Path) -> None:
    """An unavailable path at launch yields the operating system's error and the log.

    Parameters
    ----------
    tmp_path : Path
        Private directory for an executable removed after discovery.
    """
    installed = shutil.which("iverilog")
    assert installed is not None
    launcher = tmp_path / "iverilog"
    launcher.symlink_to(installed)
    found = shutil.which(str(launcher))
    assert found is not None
    launcher.unlink()
    result = run_hdl_batch(found, {}, ("-V",), ("iverilog.log",), time_limit(120))
    assert result is not None and result[0] is not None
    assert str(launcher) in result[0] and result[1] == {"iverilog.log": b""}


def test_batch_stops_elaboration_waiting_for_source(tmp_path: Path) -> None:
    """Bound a real elaboration waiting on a named pipe with no writer.

    Parameters
    ----------
    tmp_path : Path
        Directory for a source stream without a writer.
    """
    source = tmp_path / "source.sv"
    os.mkfifo(source)
    limit = time_limit(1)
    result = run_hdl_batch(shutil.which("iverilog"), {}, (str(source),), ("iverilog.log",), limit)
    assert result is not None and result[0] == f"Iverilog exceeded {limit} seconds"
    assert "iverilog.log" in result[1]


@pytest.mark.parametrize("name", ["", "..", "reports/timing.txt"])
def test_batch_requires_file_names_in_the_working_directory(name: str) -> None:
    """Only single file names may be supplied or collected.

    Parameters
    ----------
    name : str
        Invalid input or report file name.
    """
    tool = shutil.which("iverilog")
    assert tool is not None
    with pytest.raises(ValueError, match="single file name"):
        run_hdl_batch(tool, {name: b""}, (), (), time_limit(120))
    with pytest.raises(ValueError, match="single file name"):
        run_hdl_batch(tool, {}, (), (name,), time_limit(120))
