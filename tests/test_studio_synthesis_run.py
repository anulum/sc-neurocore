# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio synthesis run

"""Focused suite: TestRunSynthesis from former test_studio_synthesis.py."""

from __future__ import annotations

import resource
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import pytest

from sc_neurocore.studio import synthesis
from sc_neurocore.studio.synthesis_profiles import _TARGETS
from tests.studio_synthesis_support import run_synthesis
from tests.test_studio_synthesis_terminal import selected_request


class TestRunSynthesis:
    """Running synthesis directly."""

    def test_unknown_target_raises(self) -> None:
        """An unknown target raises ValueError."""
        with pytest.raises(ValueError, match="Unknown target"):
            run_synthesis("module t(); endmodule", "nonexistent")

    def test_non_string_verilog_raises(self) -> None:
        """Non-string Verilog raises ValueError."""
        with pytest.raises(ValueError, match="verilog_source must be a string"):
            run_synthesis(cast(Any, 123), "ice40")

    def test_empty_verilog_raises(self) -> None:
        """Empty Verilog raises ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            run_synthesis("   ", "ice40")

    def test_returns_target_field(self) -> None:
        """A run reports its target."""
        result = run_synthesis("module t(); endmodule", "ice40")
        assert result["target"] == "ice40"


def test_failed_yosys_discards_written_netlist(monkeypatch: pytest.MonkeyPatch) -> None:
    """A complete netlist written before a fatal Yosys error must never reach routing.

    Exception to the real-test rule (CEO_DIRECTIVES section 8), stated here and in
    the review record: the production script ends with ``write_json``, so no source
    and no host condition can make a real Yosys run finish the netlist and then
    fail. The test therefore appends one failing Yosys command, ``hierarchy -top
    missing_top``, after a second, complete ``write_json`` in the real script; the
    real Yosys writes the whole netlist and then exits with its own error. The
    nearest real case, a netlist the kernel cuts short, is
    ``test_a_netlist_cut_short_by_the_file_size_limit_never_reaches_routing``.
    """
    request = selected_request()
    target = request["target"]
    profile = _TARGETS[target]
    # Emit a complete result first, then fail a final design check in Yosys itself.
    monkeypatch.setitem(
        profile,
        "synth_cmd",
        f"{profile['synth_cmd']}; write_json design.json; hierarchy -top missing_top",
    )
    result = run_synthesis(request["verilog"], target, tool_status={})
    assert result["success"] is False
    assert "missing_top" in result["error"]
    assert "resources" not in result

    execution = synthesis.run_synthesis_terminal(
        request["verilog"],
        target,
        compile_traceability=request["compile_traceability"],
        cosim_parity=request["cosim_parity"],
    )
    assert execution.report["status"] == "failed"
    assert "missing_top" in execution.report["synthesis"]["error"]
    assert execution.report["place_and_route"] is None
    assert execution.netlist_json is execution.routed_design is None
    assert execution.report["artifacts"] == {"netlist_sha256": None, "routed_design_sha256": None}


@contextmanager
def _file_size_limit(limit: int) -> Iterator[None]:
    """Lower the soft ``RLIMIT_FSIZE`` of this process and its children, then restore it."""
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit if hard < 0 else min(limit, hard), hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


def test_a_netlist_cut_short_by_the_file_size_limit_never_reaches_routing() -> None:
    """A netlist Yosys could not finish writing is discarded and routing never starts.

    The soft file-size limit is lowered below the netlist for the two calls only.
    Yosys inherits it, the kernel stops it with ``SIGXFSZ`` part-way through
    ``write_json`` and part of the file stays on disk. Neither entry point reports
    resources, routes or keeps a digest; without the limit the same request
    synthesises.
    """
    request = selected_request()
    verilog, target = request["verilog"], request["target"]
    limit = 256 * 1024
    assert len(verilog.encode("utf-8")) < limit
    with _file_size_limit(limit):
        cut = run_synthesis(verilog, target, tool_status={})
        execution = synthesis.run_synthesis_terminal(
            verilog,
            target,
            compile_traceability=request["compile_traceability"],
            cosim_parity=request["cosim_parity"],
        )
    assert cut["success"] is False
    assert "resources" not in cut
    assert execution.report["status"] == "failed"
    assert execution.report["place_and_route"] is None
    assert execution.netlist_json is execution.routed_design is None
    assert execution.report["artifacts"] == {"netlist_sha256": None, "routed_design_sha256": None}
    whole = run_synthesis(verilog, target, tool_status={})
    assert whole["success"] is True
    assert whole["resources"]
