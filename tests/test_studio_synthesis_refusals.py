# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio synthesis refusals: inputs, evidence, tools and netlist reads

"""Refusals of the Studio synthesis module that a healthy host never produces.

Each case gives the public entry points one broken input, one missing or
failing tool, or one netlist that changes or cannot be read, and checks the
bounded, path-free answer. Tools are made to fail by pointing the resolver at
a path that does not exist, so the real launch fails as it would on a host
that lost the binary.
"""

from __future__ import annotations

import errno
import json
import os
import resource
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.studio import synthesis
from sc_neurocore.studio.synthesis import (
    EdaProcessLimits,
    check_tools,
    multi_target_synthesis,
    run_pnr,
    run_synthesis,
    run_synthesis_terminal,
)
from tests.test_studio_synthesis_terminal import selected_request

_MODULE = "module top(input wire a, output wire y); assign y = a; endmodule\n"


@pytest.fixture(scope="module")
def selected() -> dict[str, Any]:
    """Return real compile and co-simulation evidence, shared read-only."""
    return selected_request()


def _lost_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve every tool to a path that does not exist, as after a removed binary."""
    monkeypatch.setattr(synthesis.shutil, "which", lambda name: f"/nonexistent-tools/{name}")


def _netlist(tmp_path: Path, payload: object = None) -> Path:
    """Write a JSON netlist and return its path."""
    path = tmp_path / "design.json"
    path.write_text(json.dumps({"modules": {}} if payload is None else payload), encoding="utf-8")
    return path


def test_tools_resolved_to_a_missing_binary_are_reported_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool whose binary vanished after resolution is unavailable, not an error."""
    _lost_tools(monkeypatch)
    assert check_tools() == {
        name: {"available": False, "version": None}
        for name in ("yosys", "nextpnr_ice40", "nextpnr_ecp5", "firtool")
    }


def test_synthesis_reports_a_yosys_binary_lost_before_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launch failure of a resolved but missing Yosys is a bounded result."""
    _lost_tools(monkeypatch)
    result = run_synthesis(_MODULE, "ice40", tool_status={})
    assert result["success"] is False
    assert result["error"] == "yosys not found"
    assert "/nonexistent-tools" not in json.dumps(result)


def test_place_and_route_reports_missing_and_lost_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unresolved tool and a resolved but missing one give the same bounded answer."""
    netlist = str(_netlist(tmp_path))
    monkeypatch.setattr(synthesis.shutil, "which", lambda name: None)
    assert run_pnr(netlist, "ice40") == {"success": False, "error": "nextpnr-ice40 not found"}
    _lost_tools(monkeypatch)
    assert run_pnr(netlist, "ice40") == {"success": False, "error": "nextpnr-ice40 not found"}


def test_a_target_naming_an_unlisted_tool_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only allowlisted executables are resolved, whatever a target profile names."""
    monkeypatch.setitem(
        synthesis._TARGETS, "probe", dict(synthesis._TARGETS["ice40"], pnr="unlisted-tool")
    )
    with pytest.raises(ValueError, match="Unsupported EDA tool: unlisted-tool"):
        run_pnr(str(_netlist(tmp_path)), "probe")


def test_a_target_without_a_device_cannot_build_a_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A profile that names a router but no device is refused before any launch."""
    monkeypatch.setitem(synthesis._TARGETS, "probe", dict(synthesis._TARGETS["ice40"], device=None))
    monkeypatch.setattr(synthesis.shutil, "which", lambda name: f"/usr/bin/{name}")
    with pytest.raises(ValueError, match="PnR target device is not configured"):
        run_pnr(str(_netlist(tmp_path)), "probe")


def test_place_and_route_timeout_and_unreadable_frequency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timed-out router is reported; a frequency line without a number leaves it unset.

    Exception to the real-test rule (CEO_DIRECTIVES section 8), stated here and in
    the review record: the router's real deadline is 120 seconds, which no test may
    spend, and no released nextpnr prints a maximum frequency without a number, so
    both outcomes replace the router launch. The real routes, refusals and kept
    destinations are in
    ``test_place_and_route_refuses_a_missing_folder_and_keeps_a_blocking_destination``.
    """
    netlist = str(_netlist(tmp_path))
    monkeypatch.setattr(synthesis.shutil, "which", lambda name: f"/usr/bin/{name}")

    def timed_out(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, 120)

    monkeypatch.setattr(synthesis, "_run_eda_command", timed_out)
    assert run_pnr(netlist, "ice40") == {"success": False, "error": "PnR timed out (120s)"}

    def unreadable(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        Path(command[-1]).write_text(".device 5k\n", encoding="ascii")
        return subprocess.CompletedProcess(command, 0, "Info: Max frequency for clock: n/a\n", "")

    monkeypatch.setattr(synthesis, "_run_eda_command", unreadable)
    outcome = run_pnr(netlist, "ice40")
    assert outcome["success"] is True and outcome["max_freq_mhz"] is None


@pytest.mark.skipif(
    shutil.which("yosys") is None or shutil.which("nextpnr-ice40") is None,
    reason="needs Yosys and nextpnr-ice40",
)
def test_place_and_route_refuses_a_missing_folder_and_keeps_a_blocking_destination(
    tmp_path: Path,
) -> None:
    """A missing output folder is refused before routing; a blocked destination is kept.

    A real Yosys run writes the iCE40 netlist and the real router routes it. When
    the routed design's destination is a folder, promotion fails, the answer is
    bounded and the folder is left as it was.
    """
    (tmp_path / "top.v").write_text(_MODULE, encoding="utf-8")
    subprocess.run(
        ["yosys", "-q", "-p", "read_verilog top.v; synth_ice40 -top top; write_json design.json"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    netlist = str(tmp_path / "design.json")
    unavailable = run_pnr(netlist, "ice40", output_dir=tmp_path / "missing")
    assert unavailable == {"success": False, "error": "PnR working directory is unavailable"}
    destination = tmp_path / "design.asc"
    destination.mkdir()
    (destination / "kept").write_bytes(b"earlier")
    blocked = run_pnr(netlist, "ice40", output_dir=tmp_path)
    assert blocked == {"success": False, "error": "PnR command or output failed"}
    assert (destination / "kept").read_bytes() == b"earlier"
    routed = run_pnr(netlist, "ice40", output_dir=tmp_path / "fresh")
    assert routed == {"success": False, "error": "PnR working directory is unavailable"}
    (tmp_path / "fresh").mkdir()
    assert run_pnr(netlist, "ice40", output_dir=tmp_path / "fresh")["success"] is True
    assert (tmp_path / "fresh" / "design.asc").stat().st_size > 0


def test_a_netlist_that_cannot_be_inspected_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A descriptor that cannot be inspected is closed and reported without a path."""
    netlist = str(_netlist(tmp_path))
    real_open, real_fstat, real_close = os.open, os.fstat, os.close
    leaf: list[int] = []
    closed: list[int] = []

    def recording_open(
        path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if path == "design.json":
            leaf.append(fd)
        return fd

    def failing_fstat(fd: int) -> os.stat_result:
        if fd in leaf:
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_fstat(fd)

    def recording_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(synthesis.os, "open", recording_open)
    monkeypatch.setattr(synthesis.os, "fstat", failing_fstat)
    monkeypatch.setattr(synthesis.os, "close", recording_close)
    assert run_pnr(netlist, "ice40") == {"success": False, "error": "PnR input cannot be opened"}
    assert len(leaf) == 1 and leaf[0] in closed


def test_a_netlist_that_grows_after_inspection_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bytes beyond the limit are refused even when the inspected size was within it."""
    netlist = _netlist(tmp_path, {"modules": {"padding": "x" * 64}})
    real_open, real_fstat = os.open, os.fstat
    leaf: list[int] = []

    def recording_open(
        path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if path == "design.json":
            leaf.append(fd)
        return fd

    def stale_size(fd: int) -> os.stat_result:
        fields = list(real_fstat(fd))
        if fd in leaf:
            fields[6] = 0
        return os.stat_result(fields)

    monkeypatch.setattr(synthesis, "_MAX_TERMINAL_ARTIFACT_BYTES", 16)
    monkeypatch.setattr(synthesis.os, "open", recording_open)
    monkeypatch.setattr(synthesis.os, "fstat", stale_size)
    assert run_pnr(str(netlist), "ice40") == {
        "success": False,
        "error": "PnR input exceeds 16 MiB size limit",
    }


@pytest.mark.parametrize(
    ("open_errno", "lstat_fails", "message"),
    [
        (errno.ELOOP, False, "PnR input must not be a symlink"),
        (errno.ENOTDIR, True, "PnR input is not a regular file"),
    ],
    ids=["loop", "vanished"],
)
def test_a_confined_directory_step_that_fails_is_named_without_a_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    open_errno: int,
    lstat_fails: bool,
    message: str,
) -> None:
    """A directory step refused by the kernel maps to one path-free reason.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Root that confines the read.
    monkeypatch : pytest.MonkeyPatch
        Injects the kernel refusal for the directory step.
    open_errno : int
        Error the directory open reports.
    lstat_fails : bool
        Whether the step also disappears before it can be inspected.
    message : str
        The reason the caller must receive.
    """
    (tmp_path / "jobs").mkdir()
    _netlist(tmp_path / "jobs")
    real_open, real_lstat = os.open, os.lstat

    def refusing_open(
        path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if path == "jobs" and dir_fd is not None:
            raise OSError(open_errno, os.strerror(open_errno))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def failing_lstat(path: Any, *, dir_fd: int | None = None) -> os.stat_result:
        if lstat_fails and path == "jobs":
            raise OSError(errno.ENOENT, os.strerror(errno.ENOENT))
        return real_lstat(path, dir_fd=dir_fd)

    monkeypatch.setattr(synthesis.os, "open", refusing_open)
    monkeypatch.setattr(synthesis.os, "lstat", failing_lstat)
    result = run_pnr("jobs/design.json", "ice40", allowed_root=tmp_path)
    assert result == {"success": False, "error": message}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "expected top-level object"),
        ({"modules": {"top": []}}, "module 'top' must be an object"),
        ({"modules": {"top": {"cells": {"u0": []}}}}, r"module 'top.cells.u0' must be an object"),
        ({"modules": {"top": {"cells": {}, "netnames": []}}}, r"'top.netnames' must be an object"),
    ],
    ids=["top-level", "module", "cell", "netnames"],
)
def test_a_malformed_yosys_netlist_is_refused_by_location(
    tmp_path: Path, payload: object, message: str
) -> None:
    """Every malformed level of a Yosys netlist is refused and named.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the netlist.
    payload : object
        Netlist with one malformed level.
    message : str
        A pattern naming that level.
    """
    with pytest.raises(ValueError, match=message):
        synthesis._parse_yosys_json(str(_netlist(tmp_path, payload)), "ice40")


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (7, "must be a string"),
        ("  \n", "must not be empty"),
        ("// " + "x" * (2 * 1024 * 1024), "exceeds 2 MiB"),
    ],
    ids=["type", "empty", "size"],
)
def test_source_text_is_checked_before_any_tool_runs(source: Any, message: str) -> None:
    """Single-target and multi-target synthesis refuse the same malformed source.

    Parameters
    ----------
    source : Any
        Source that is not text, is blank, or is too large.
    message : str
        A pattern the refusal must match.
    """
    with pytest.raises(ValueError, match=message):
        run_synthesis(source, "ice40")
    with pytest.raises(ValueError, match=message):
        multi_target_synthesis(source)


@pytest.mark.parametrize(
    ("source", "target", "message"),
    [
        ("  \n", "ecp5", "non-empty string"),
        ("// " + "x" * (2 * 1024 * 1024), "ecp5", "exceeds 2 MiB"),
        (_MODULE, "no-such-target", "Unknown target"),
    ],
    ids=["empty", "size", "target"],
)
def test_terminal_checks_source_and_target_before_the_evidence(
    selected: dict[str, Any], source: str, target: str, message: str
) -> None:
    """The terminal refuses a malformed source or target before reading evidence.

    Parameters
    ----------
    selected : dict
        Real compile and co-simulation evidence.
    source : str
        RTL text given to the terminal.
    target : str
        Requested target.
    message : str
        A pattern the refusal must match.
    """
    with pytest.raises(ValueError, match=message):
        run_synthesis_terminal(
            source,
            target,
            compile_traceability=selected["compile_traceability"],
            cosim_parity=selected["cosim_parity"],
        )


@pytest.mark.parametrize(
    ("record", "path", "value", "message"),
    [
        ("compile_traceability", ("schema_version",), "other.v9", r"compile-traceability\.v1"),
        ("compile_traceability", ("status",), "failed", "not completed"),
        ("compile_traceability", ("output",), None, "compile evidence is malformed"),
        ("compile_traceability", ("input_sha256",), "0" * 64, "input digest is invalid"),
        ("compile_traceability", ("source_payload", "dt"), "0.1", "source dt is invalid"),
        ("compile_traceability", ("source_payload", "params"), [], "parameters are invalid"),
        (
            "compile_traceability",
            ("source_payload", "params", "delta_theta"),
            True,
            "parameters are invalid",
        ),
        ("cosim_parity", ("configuration",), None, "co-simulation evidence is malformed"),
        ("cosim_parity", ("module_name",), "another_module", "module does not match"),
    ],
    ids=[
        "schema",
        "status",
        "output",
        "input-digest",
        "dt",
        "params",
        "param-value",
        "configuration",
        "module",
    ],
)
def test_terminal_refuses_each_malformed_evidence_field(
    selected: dict[str, Any], record: str, path: tuple[str, ...], value: object, message: str
) -> None:
    """One malformed field of either evidence record is refused by name.

    Parameters
    ----------
    selected : dict
        Real compile and co-simulation evidence.
    record : str
        Which evidence record is altered.
    path : tuple of str
        Keys leading to the altered field.
    value : object
        The malformed value.
    message : str
        A pattern the refusal must match.
    """
    evidence = {key: deepcopy(selected[key]) for key in ("compile_traceability", "cosim_parity")}
    holder = evidence[record]
    for key in path[:-1]:
        holder = holder[key]
    holder[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        run_synthesis_terminal(selected["verilog"], "ecp5", **evidence)


@pytest.mark.parametrize(
    ("routed_bytes", "message"),
    [(None, "without a routed-design artefact"), (32, "exceeds 16 MiB artefact limit")],
    ids=["absent", "oversized"],
)
def test_terminal_does_not_report_success_without_a_usable_routed_design(
    selected: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    routed_bytes: int | None,
    message: str,
) -> None:
    """A router that claims success must leave a routed design within the limit.

    Parameters
    ----------
    selected : dict
        Real compile and co-simulation evidence.
    monkeypatch : pytest.MonkeyPatch
        Replaces the two tool launches by their recorded outcomes.
    routed_bytes : int or None
        Size of the routed design the router leaves, or ``None`` for no file.
    message : str
        The reason the terminal must report.
    """

    def synthesised(
        source: str, target: str, *, root: Path, **_: object
    ) -> tuple[dict[str, Any], Path]:
        json_path = root / "design.json"
        json_path.write_text('{"modules": {}}', encoding="utf-8")
        return {"success": True, "target": target}, json_path

    def routed(json_path: str, target: str, **_: object) -> dict[str, Any]:
        if routed_bytes is not None:
            Path(json_path).with_suffix(".config").write_bytes(b"r" * routed_bytes)
        return {"success": True}

    monkeypatch.setattr(synthesis, "_run_synthesis_in_directory", synthesised)
    monkeypatch.setattr(synthesis, "run_pnr", routed)
    monkeypatch.setattr(synthesis, "_MAX_TERMINAL_ARTIFACT_BYTES", 16)
    execution = run_synthesis_terminal(
        selected["verilog"],
        "ecp5",
        compile_traceability=selected["compile_traceability"],
        cosim_parity=selected["cosim_parity"],
    )
    assert execution.routed_design is None
    assert execution.report["success"] is False
    assert message in json.dumps(execution.report)


def test_empty_limits_launch_without_a_hook_and_set_limits_stay_under_the_hard_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Limits reach the child only when set, and never above the host's hard ceiling."""
    netlist = str(_netlist(tmp_path))
    monkeypatch.setattr(synthesis.shutil, "which", lambda name: f"/usr/bin/{name}")
    launches: list[dict[str, Any]] = []

    def recorded(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        launches.append(options)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(synthesis.subprocess, "run", recorded)
    run_pnr(netlist, "ice40", process_limits=EdaProcessLimits())
    run_pnr(
        netlist,
        "ice40",
        process_limits=EdaProcessLimits(cpu_seconds=2.5, address_space_bytes=4096),
    )
    assert "preexec_fn" not in launches[0]
    hook = launches[1]["preexec_fn"]

    applied: dict[int, tuple[int, int]] = {}
    hard = {resource.RLIMIT_CPU: 2, resource.RLIMIT_AS: resource.RLIM_INFINITY}
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (hard[kind], hard[kind]))
    monkeypatch.setattr(resource, "setrlimit", lambda kind, limits: applied.update({kind: limits}))
    hook()
    assert applied == {resource.RLIMIT_CPU: (2, 2), resource.RLIMIT_AS: (4096, 4096)}

    hard[resource.RLIMIT_CPU], hard[resource.RLIMIT_AS] = resource.RLIM_INFINITY, 1024
    hook()
    assert applied == {resource.RLIMIT_CPU: (3, 3), resource.RLIMIT_AS: (1024, 1024)}
