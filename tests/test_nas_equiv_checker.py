# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestEquivChecker from former test_nas.py

"""Generate equivalence miters and distinguish proofs, refutations and tool errors."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from sc_neurocore.compiler._sby_runner import run_sby_task
from sc_neurocore.nas.equiv import (
    EQUIV_DIR,
    HDL_DIR,
    check_equivalence,
    generate_miter,
    generate_sby,
)
from tools.host_limits import time_limit

_UPDATE = "assign v_next = v + dv_leak + dv_input + noise_in;"
_RESET = "v_out     <= V_REST;"


class TestEquivChecker:
    """Formal equivalence checking."""

    def test_check_no_run(self) -> None:
        """A check that is not run says so and does not pass."""
        r = check_equivalence(run=False)
        assert r.status == "NOT_RUN"
        assert r.passed is False
        assert "Not run" in r.log

    def test_generate_miter(self) -> None:
        """The miter instantiates both designs and takes the clock as its port."""
        v = generate_miter("sc_lif_neuron", "sc_lif_reference", "equiv_test")
        assert "module equiv_test (input wire clk);" in v
        assert "always #" not in v
        assert "sc_lif_neuron" in v
        assert "sc_lif_reference" in v
        assert "assert" in v

    def test_generate_sby(self) -> None:
        """The SBY file runs to depth 20 on the miter and reads each file by name."""
        s = generate_sby("equiv_test", ["a.v", "../b.v", "c.v"], depth=20)
        assert "depth 20" in s
        assert "read -formal a.v" in s
        assert "read -formal b.v" in s
        assert "../b.v" in s.split("[files]", 1)[1]
        assert "prep -top equiv_test" in s
        assert "timeout" not in s

    def test_generate_sby_time_limit(self) -> None:
        """A time limit becomes a SymbiYosys option."""
        limit = math.ceil(time_limit(7))
        assert f"\ntimeout {limit}\n" in generate_sby("t", ["a.v"], depth=5, timeout_s=limit)

    def test_generate_miter_custom_width(self) -> None:
        """A custom data width reaches the miter."""
        v = generate_miter("dut", "ref", "top", data_width=8, fraction=4)
        assert "DATA_WIDTH = 8" in v
        assert "FRACTION = 4" in v


def test_the_lif_neuron_is_proved_against_its_reference() -> None:
    """A real SymbiYosys run proves the LIF neuron against its reference to the requested depth."""
    r = check_equivalence(
        run=True, timeout_s=math.ceil(time_limit(300)), depth=8, data_width=8, fraction=4
    )
    assert (r.status, r.passed, r.depth) == ("PROVED", True, 8)
    assert "DONE (PASS" in r.log


def test_a_reference_one_lsb_off_is_refuted(tmp_path: Path) -> None:
    """A reference whose update adds one LSB is refuted, not proved."""
    text = (EQUIV_DIR / "sc_lif_reference.v").read_text(encoding="utf-8")
    assert text.count(_UPDATE) == 1
    (tmp_path / "sc_lif_reference.v").write_text(
        text.replace(_UPDATE, _UPDATE[:-1] + " + 1;"), encoding="utf-8"
    )
    r = check_equivalence(
        run=True,
        timeout_s=math.ceil(time_limit(300)),
        depth=8,
        data_width=8,
        fraction=4,
        ref_dir=tmp_path,
    )
    assert (r.status, r.passed) == ("REFUTED", False)
    assert "DONE (FAIL" in r.log


def test_a_malformed_reference_is_an_error_not_a_refutation(tmp_path: Path) -> None:
    """A reference that does not parse ends the run with ERROR."""
    (tmp_path / "sc_lif_reference.v").write_text("module sc_lif_reference(;\nendmodule\n")
    r = check_equivalence(
        run=True,
        timeout_s=math.ceil(time_limit(300)),
        depth=5,
        data_width=8,
        fraction=4,
        ref_dir=tmp_path,
    )
    assert (r.status, r.passed) == ("ERROR", False)


def test_a_proof_past_its_time_limit_times_out() -> None:
    """A deep full-width proof stopped by its one-second limit reports TIMEOUT."""
    r = check_equivalence(
        run=True,
        depth=400,
        timeout_s=1,  # expires: stop a deliberately deep proof before completion
    )
    assert (r.status, r.passed) == ("TIMEOUT", False)


def test_a_run_writes_nothing_into_the_hdl_tree() -> None:
    """The proof runs in a temporary directory; hdl/equiv/ is unchanged afterwards."""
    before = sorted(p.name for p in EQUIV_DIR.iterdir())
    check_equivalence(
        run=True, timeout_s=math.ceil(time_limit(300)), depth=5, data_width=8, fraction=4
    )
    assert sorted(p.name for p in EQUIV_DIR.iterdir()) == before


def test_a_missing_toolchain_is_reported(tmp_path: Path) -> None:
    """In a process whose PATH holds no SymbiYosys, a run reports TOOL_MISSING."""
    code = (
        "from sc_neurocore.nas.equiv import check_equivalence\n"
        "r = check_equivalence(run=True, depth=5)\n"
        "print(r.status, r.passed)\n"
    )
    env = {**os.environ, "PATH": str(tmp_path), "PYTHONPATH": os.pathsep.join(sys.path)}
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(30),
    )
    assert out.stdout.split() == ["TOOL_MISSING", "False"]


def test_a_missing_source_is_refused_by_name() -> None:
    """A DUT whose source file does not exist is refused with its path."""
    with pytest.raises(ValueError, match=r"Verilog source not found: .*no_such_neuron\.v$"):
        check_equivalence(dut_verilog="no_such_neuron", run=True)


@pytest.mark.parametrize("name", ["../sc_lif_neuron", "sc lif", "", "9lif"])
def test_a_module_name_that_is_not_an_identifier_is_refused(name: str) -> None:
    """Module names become file and module names, so only identifiers are accepted."""
    with pytest.raises(ValueError, match="Verilog identifier"):
        check_equivalence(dut_verilog=name)


def test_equal_module_names_are_refused() -> None:
    """A module cannot be checked against itself."""
    with pytest.raises(ValueError, match="must differ"):
        check_equivalence(dut_verilog="sc_lif_reference")


@pytest.mark.parametrize("depth", [0, 1, 4])
def test_a_depth_that_compares_nothing_is_refused(depth: int) -> None:
    """The reset lasts longer than such a check, which used to report PROVED."""
    with pytest.raises(ValueError, match=f"at least 5: a check of depth {depth} ends before"):
        check_equivalence(depth=depth)


def test_the_least_depth_reaches_the_first_comparison(tmp_path: Path) -> None:
    """A reference that is wrong only in the first clock after the reset is refuted."""
    text = (EQUIV_DIR / "sc_lif_reference.v").read_text(encoding="utf-8")
    assert text.count(_RESET) == 1
    (tmp_path / "sc_lif_reference.v").write_text(
        text.replace(_RESET, _RESET[:-1] + " + 1;"), encoding="utf-8"
    )
    r = check_equivalence(
        run=True,
        timeout_s=math.ceil(time_limit(300)),
        depth=5,
        data_width=8,
        fraction=4,
        ref_dir=tmp_path,
    )
    assert (r.status, r.passed) == ("REFUTED", False)


@pytest.mark.parametrize("seconds", [0, -1])
def test_a_time_limit_below_one_is_refused(seconds: int) -> None:
    """A time limit below one second is refused."""
    with pytest.raises(ValueError, match="at least 1"):
        check_equivalence(timeout_s=seconds)


def test_the_prebuilt_miter_is_the_generated_one() -> None:
    """hdl/equiv/equiv_lif.v is generate_miter's output under its comment header."""
    shipped = (EQUIV_DIR / "equiv_lif.v").read_text(encoding="utf-8")
    body = "".join(line for line in shipped.splitlines(keepends=True) if not line.startswith("//"))
    assert body.lstrip("\n") == generate_miter("sc_lif_neuron", "sc_lif_reference", "equiv_lif")


def test_the_prebuilt_lif_proof_runs_as_shipped(tmp_path: Path) -> None:
    """hdl/equiv/equiv_lif.sby, run from a copy of the tree, proves the LIF neuron to depth 30."""
    shutil.copyfile(HDL_DIR / "sc_lif_neuron.v", tmp_path / "sc_lif_neuron.v")
    work = tmp_path / "equiv"
    work.mkdir()
    for name in ("equiv_lif.sby", "equiv_lif.v", "sc_lif_reference.v"):
        shutil.copyfile(EQUIV_DIR / name, work / name)
    outcome = run_sby_task(work, "equiv_lif.sby", timeout_s=time_limit(600.0))
    assert outcome.verdict == "PASS"
    assert "bmc: depth 30" in (EQUIV_DIR / "equiv_lif.sby").read_text(encoding="utf-8")
