# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Netlists the Studio cannot read safely

"""Netlists that cannot be read, or that change while place and route reads them.

The program under test is a child process with the real kernel, the real files and
the real 16 MiB limit. The tracer lets the kernel refuse one call or stops the
process between two calls, and the test changes the files meanwhile.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from sc_neurocore.studio.synthesis import run_pnr
from tests.traced_interpreter import (
    NO_TRACER,
    TRACER,
    run_with_a_pause,
    run_with_a_refused_call,
)

_LIMIT = 16 * 1024 * 1024
_NETLIST = '{"modules": {}}'
_READ_DIRECTLY = """
import json, sys
from sc_neurocore.studio.synthesis import run_pnr
print(json.dumps(run_pnr(sys.argv[1], "ice40")))
"""
_READ_BELOW_A_ROOT = """
import json, sys
from pathlib import Path
from sc_neurocore.studio.synthesis import run_pnr
print(json.dumps(run_pnr("jobs/design.json", "ice40", allowed_root=Path(sys.argv[1]))))
"""
_NEEDS_THE_TRACER = pytest.mark.skipif(TRACER is None, reason=NO_TRACER)


@_NEEDS_THE_TRACER
def test_a_netlist_that_cannot_be_inspected_is_refused(tmp_path: Path) -> None:
    """An open file whose state the kernel cannot tell is refused without a path."""
    netlist = tmp_path / "design.json"
    netlist.write_text(_NETLIST, encoding="utf-8")
    done = run_with_a_refused_call(
        tmp_path,
        _READ_DIRECTLY,
        str(netlist),
        calls="fstat,newfstatat",
        path=str(netlist),
        error="EIO",
    )
    assert json.loads(done.stdout) == {"success": False, "error": "PnR input cannot be opened"}


@_NEEDS_THE_TRACER
def test_a_netlist_that_grows_after_inspection_is_refused(tmp_path: Path) -> None:
    """Bytes beyond the limit are refused also when they arrive after the size was read."""
    netlist = tmp_path / "design.json"
    netlist.write_text(_NETLIST, encoding="utf-8")
    done = run_with_a_pause(
        tmp_path,
        _READ_DIRECTLY,
        str(netlist),
        calls="fstat,newfstatat",
        path=str(netlist),
        meanwhile=lambda: os.truncate(netlist, _LIMIT + 1),
    )
    assert json.loads(done.stdout) == {
        "success": False,
        "error": "PnR input exceeds 16 MiB size limit",
    }


@_NEEDS_THE_TRACER
def test_a_folder_step_that_is_a_link_is_refused_on_kernels_that_say_so(tmp_path: Path) -> None:
    """Linux calls a link in a folder step no folder; other kernels name the link."""
    (tmp_path / "root" / "jobs").mkdir(parents=True)
    (tmp_path / "root" / "jobs" / "design.json").write_text(_NETLIST, encoding="utf-8")
    done = run_with_a_refused_call(
        tmp_path,
        _READ_BELOW_A_ROOT,
        str(tmp_path / "root"),
        calls="openat",
        path="jobs",
        error="ELOOP",
    )
    assert json.loads(done.stdout) == {
        "success": False,
        "error": "PnR input must not be a symlink",
    }


@_NEEDS_THE_TRACER
def test_a_folder_step_that_vanishes_after_the_refusal_is_no_regular_file(tmp_path: Path) -> None:
    """A link that is gone before it can be inspected leaves only what the kernel said."""
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "elsewhere").mkdir()
    (root / "jobs").symlink_to(tmp_path / "elsewhere")
    assert run_pnr("jobs/design.json", "ice40", allowed_root=root) == {
        "success": False,
        "error": "PnR input must not be a symlink",
    }
    done = run_with_a_pause(
        tmp_path,
        _READ_BELOW_A_ROOT,
        str(root),
        calls="openat",
        path="jobs",
        meanwhile=(root / "jobs").unlink,
    )
    assert json.loads(done.stdout) == {
        "success": False,
        "error": "PnR input is not a regular file",
    }


@pytest.mark.parametrize(
    "content",
    ["[" * 200_000, '{"modules": ' * 200_000, '{"modules": ' + "9" * 5000 + "}"],
    ids=["nested-lists", "nested-objects", "long-number"],
)
def test_a_netlist_beyond_the_reader_is_refused(tmp_path: Path, content: str) -> None:
    """A netlist small enough to read, but not to decode, ends in an answer.

    Parameters
    ----------
    tmp_path : Path
        Folder for the netlist.
    content : str
        Text the JSON reader gives up on.
    """
    netlist = tmp_path / "design.json"
    netlist.write_text(content, encoding="utf-8")
    assert run_pnr(str(netlist), "ice40") == {
        "success": False,
        "error": "PnR input JSON nests too deeply or holds a number with too many digits",
    }
